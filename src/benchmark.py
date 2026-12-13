import gc
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from model import LanguageModel, RotaryEmbedding

with open('config.yaml', encoding='utf-8') as file:
    config = yaml.safe_load(file)

vocab_size = config['vocab_size']
embedding_dim = config['embedding_dim']
block_size = config['block_size']
num_heads = config['num_heads']
num_layers = config['num_layers']
batch_size = config['batch_size']
seed = config['seed']
tie_weights = config['tie_weights']
rope_theta = config['rope_theta']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'
torch.manual_seed(seed)

head_size = embedding_dim // num_heads
warmup = 10
forward_iterations = 50
train_iterations = 20
tests = {}


def check_difference(name, difference, atol):
    passed = math.isfinite(difference) and difference <= atol
    tests[name] = {
        'max_abs_error': difference,
        'atol': atol,
        'passed': passed,
    }
    print(name, difference, 'atol', atol)
    if not passed:
        raise AssertionError(f'{name}: {difference} exceeds {atol}')


def check_rope():
    rope = RotaryEmbedding(head_size, rope_theta).to(device)
    x = torch.randn(
        batch_size, num_heads, block_size, head_size, device=device
    )
    rotated_x = rope(x)
    original_norm = torch.linalg.vector_norm(x, dim=-1)
    rotated_norm = torch.linalg.vector_norm(rotated_x, dim=-1)
    norm_diff = (original_norm - rotated_norm).abs().max().item()
    check_difference('rope_norm', norm_diff, 1e-5)

    original_zero = x[:, :, 0, :]
    rotated_zero = rotated_x[:, :, 0, :]
    zero_diff = (original_zero - rotated_zero).abs().max().item()
    check_difference('rope_zero_position', zero_diff, 0.0)

    q = torch.randn(batch_size, num_heads, 1, head_size, device=device)
    k = torch.randn(batch_size, num_heads, 1, head_size, device=device)
    q = q.expand(-1, -1, block_size, -1)
    k = k.expand(-1, -1, block_size, -1)
    rotated_q = rope(q)
    rotated_k = rope(k)

    score_first = (rotated_q[:, :, 0, :] * rotated_k[:, :, 5, :]).sum(dim=-1)
    score_second = (rotated_q[:, :, 10, :] * rotated_k[:, :, 15, :]).sum(
        dim=-1
    )
    relative_diff = (score_first - score_second).abs().max().item()
    check_difference('rope_relative_position', relative_diff, 2e-5)


def make_model(use_sdpa, use_rope):
    return LanguageModel(
        vocab_size,
        embedding_dim,
        block_size,
        num_heads,
        num_layers,
        use_sdpa=use_sdpa,
        tie_weights=tie_weights,
        use_rope=use_rope,
        rope_theta=rope_theta,
    )


@torch.no_grad()
def check_attention(input_ids, use_rope):
    name = 'rope' if use_rope else 'absolute'
    model_manual = make_model(False, use_rope).to(device)
    model_sdpa = make_model(True, use_rope).to(device)
    model_sdpa.load_state_dict(model_manual.state_dict())
    model_manual.eval()
    model_sdpa.eval()

    prefix_length = block_size // 2
    modified_ids = input_ids.clone()
    modified_ids[:, prefix_length:] = (
        modified_ids[:, prefix_length:] + 1
    ) % vocab_size

    logits_manual = model_manual(input_ids)
    logits_sdpa = model_sdpa(input_ids)
    expected_shape = (batch_size, block_size, vocab_size)
    if (
        logits_manual.shape != expected_shape
        or logits_sdpa.shape != expected_shape
    ):
        raise AssertionError('Unexpected logits shape')
    max_diff = (logits_manual - logits_sdpa).abs().max().item()
    check_difference(f'manual_vs_sdpa_{name}', max_diff, 1e-5)

    for mode, model, logits_original in (
        ('manual', model_manual, logits_manual),
        ('sdpa', model_sdpa, logits_sdpa),
    ):
        logits_modified = model(modified_ids)
        original_prefix = logits_original[:, :prefix_length, :]
        modified_prefix = logits_modified[:, :prefix_length, :]
        causal_diff = (original_prefix - modified_prefix).abs().max().item()
        check_difference(f'causal_{mode}_{name}', causal_diff, 1e-6)


def start_measurement():
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def finish_measurement(start_time, iterations):
    if device == 'cuda':
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    peak_mib = None
    if device == 'cuda':
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    return (end_time - start_time) / iterations * 1000, peak_mib


def benchmark_forward(model, input_ids, iterations=50):
    model.eval()

    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=use_amp
            ):
                model(input_ids)

        start_time = start_measurement()
        for _ in range(iterations):
            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=use_amp
            ):
                model(input_ids)

        return finish_measurement(start_time, iterations)


def benchmark_train(model, input_ids, targets, iterations=20):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['learning_rate']
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    def train_step():
        optimizer.zero_grad()

        with torch.autocast(
            device_type=device, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(input_ids)
            loss = criterion(
                logits.reshape(-1, vocab_size), targets.reshape(-1)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config['max_grad_norm']
        )
        scaler.step(optimizer)
        scaler.update()
        return loss.detach()

    losses = [train_step() for _ in range(warmup)]

    param = model.token_embedding.weight
    initial_step = int(optimizer.state[param]['step'].item())
    start_time = start_measurement()
    for _ in range(iterations):
        losses.append(train_step())
    elapsed, peak_mib = finish_measurement(start_time, iterations)
    updates = int(optimizer.state[param]['step'].item()) - initial_step
    if not torch.isfinite(torch.stack(losses)).all() or updates != iterations:
        raise AssertionError('Invalid loss or skipped timed update')
    for p in model.parameters():
        if (
            p.grad is None
            or not torch.isfinite(p).all()
            or not torch.isfinite(p.grad).all()
        ):
            raise AssertionError('Non-finite parameter or gradient')
    return elapsed, peak_mib, updates


def benchmark_model(use_sdpa, use_rope, input_ids, targets, initial_state):
    # Keep one model on the GPU and reuse the same shared layers.
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    model = make_model(use_sdpa, use_rope)
    state = model.state_dict()
    for key in state:
        if key in initial_state:
            state[key] = initial_state[key]
    model.load_state_dict(state)
    model = model.to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    forward_time, forward_peak = benchmark_forward(
        model, input_ids, forward_iterations
    )
    train_time, train_peak, updates = benchmark_train(
        model, input_ids, targets, train_iterations
    )
    return {
        'parameters': parameters,
        'forward_ms': forward_time,
        'training_step_ms': train_time,
        'forward_peak_mib': forward_peak,
        'training_peak_mib': train_peak,
        'optimizer_updates': updates,
        'finite_losses_and_final_gradients_and_weights': True,
    }


check_rope()
input_ids = torch.randint(
    0, vocab_size, (batch_size, block_size), device=device
)
targets = torch.randint(0, vocab_size, (batch_size, block_size), device=device)
check_attention(input_ids, use_rope=True)
check_attention(input_ids, use_rope=False)

initial_state = make_model(True, False).state_dict()
variants = {}
for name, use_sdpa, use_rope in (
    ('manual_rope', False, True),
    ('sdpa_rope', True, True),
    ('sdpa_absolute', True, False),
):
    variants[name] = benchmark_model(
        use_sdpa, use_rope, input_ids, targets, initial_state
    )
    print(name, variants[name])

rope_params = variants['sdpa_rope']['parameters']
absolute_params = variants['sdpa_absolute']['parameters']
saved_params = absolute_params - rope_params
reduction = saved_params / absolute_params * 100
if saved_params != block_size * embedding_dim:
    raise AssertionError('Unexpected difference in parameter counts')

speedups = {}
for comparison, baseline in (
    ('manual_over_sdpa_rope', 'manual_rope'),
    ('absolute_over_rope_sdpa', 'sdpa_absolute'),
):
    speedups[comparison] = {
        'forward': (
            variants[baseline]['forward_ms']
            / variants['sdpa_rope']['forward_ms']
        ),
        'training_step': (
            variants[baseline]['training_step_ms']
            / variants['sdpa_rope']['training_step_ms']
        ),
    }

report = {
    'environment': {
        'device': torch.cuda.get_device_name(0) if use_amp else 'cpu',
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
    },
    'settings': {
        'seed': seed,
        'input_shape': list(input_ids.shape),
        'logits_shape': [batch_size, block_size, vocab_size],
        'tie_weights': tie_weights,
        'test_precision': 'FP32',
        'test_rtol': 0.0,
        'precision': 'FP16 autocast' if use_amp else 'FP32',
        'warmup_iterations': warmup,
        'forward_iterations': forward_iterations,
        'training_iterations': train_iterations,
        'memory': 'Peak PyTorch allocation in MiB after warmup, one model',
    },
    'tests': tests,
    'variants': variants,
    'speedups': speedups,
    'parameters': {
        'absolute': absolute_params,
        'rope': rope_params,
        'saved': saved_params,
        'reduction_percent': reduction,
    },
}
print('Speedups:', speedups)
print('Parameters:', report['parameters'])
Path('reports').mkdir(exist_ok=True)
with open('reports/benchmark.json', 'w', encoding='utf-8') as file:
    json.dump(report, file, indent=2, allow_nan=False)
    file.write('\n')
