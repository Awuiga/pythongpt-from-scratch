import time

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
use_rope = config['use_rope']
rope_theta = config['rope_theta']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'
torch.manual_seed(seed)

head_size = embedding_dim // num_heads

rope = RotaryEmbedding(head_size, rope_theta).to(device)

x = torch.randn(
    batch_size,
    num_heads,
    block_size,
    head_size,
    device = device
)
rotated_x = rope(x)
original_norm = torch.linalg.vector_norm(x, dim = -1)
rotated_norm = torch.linalg.vector_norm(rotated_x, dim = -1)
norm_diff = (original_norm - rotated_norm).abs().max().item()
print('RoPE norm difference:', norm_diff)

original_zero = x[:, :, 0, :]
rotated_zero = rotated_x[:, :, 0, :]
zero_diff = (original_zero - rotated_zero).abs().max().item()
print('RoPE zero position difference:', zero_diff)

q = torch.randn(
    batch_size, num_heads, 1, head_size, device = device
)

k = torch.randn(
    batch_size, num_heads, 1, head_size, device = device
)

q = q.expand(-1, -1, block_size, -1)
k = k.expand(-1, -1, block_size, -1)

rotated_q = rope(q)
rotated_k = rope(k)

score_first = (
    rotated_q[:, :, 0, :] * rotated_k[:, :, 5, :]
).sum(dim = -1)

score_second = (
    rotated_q[:, :, 10, :] * rotated_k[:, :, 15, :]
).sum(dim = -1)

relative_diff = (score_first - score_second).abs().max().item()
print('RoPE relative position difference:', relative_diff)

model_manual = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa = False,
    tie_weights = tie_weights,
    use_rope = use_rope,
    rope_theta = rope_theta
).to(device)

model_sdpa = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa = True,
    tie_weights = tie_weights,
    use_rope = use_rope,
    rope_theta = rope_theta
).to(device)

model_sdpa.load_state_dict(model_manual.state_dict())

model_manual.eval()
model_sdpa.eval()

input_ids = torch.randint(
    0, vocab_size, (batch_size, block_size), device = device
)

prefix_length = block_size // 2
modified_ids = input_ids.clone()

modified_ids[:, prefix_length:] = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size - prefix_length),
    device = device
)

with torch.no_grad():
    logits_original = model_sdpa(input_ids)
    logits_modified = model_sdpa(modified_ids)

    original_prefix = logits_original[:, :prefix_length, :]
    modified_prefix = logits_modified[:, :prefix_length, :]
    causal_diff_sdpa = (original_prefix - modified_prefix).abs().max().item()

print('SDPA causal difference:', causal_diff_sdpa)

with torch.no_grad():
    logits_original = model_manual(input_ids)
    logits_modified = model_manual(modified_ids)

    original_prefix = logits_original[:, :prefix_length, :]
    modified_prefix = logits_modified[:, :prefix_length, :]
    causal_diff_manual = (original_prefix - modified_prefix).abs().max().item()

print('Manual causal difference:', causal_diff_manual)

del logits_original, logits_modified
del original_prefix, modified_prefix
del x, rotated_x, q, k, rotated_q, rotated_k

targets = torch.randint(
    0, vocab_size, (batch_size, block_size), device = device
)

with torch.no_grad():
    logits_manual = model_manual(input_ids)
    logits_sdpa = model_sdpa(input_ids)
    max_diff = (logits_manual - logits_sdpa).abs().max().item()
print('Max difference:', max_diff)

del logits_manual, logits_sdpa

def benchmark_forward(model, input_ids, iterations=50):
    model.eval()

    with torch.no_grad():
        for _ in range(10):
            with torch.autocast(
                device_type = device,
                dtype = torch.float16,
                enabled = use_amp
            ):
                model(input_ids)

        if device == 'cuda':
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        for _ in range(iterations):
            with torch.autocast(
                device_type = device, 
                dtype = torch.float16,
                enabled = use_amp
            ):
                model(input_ids)

        if device == 'cuda':
            torch.cuda.synchronize()

        end_time = time.perf_counter()

    return (end_time - start_time) / iterations * 1000

def benchmark_train(model, input_ids, targets, iterations=20):
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr = config['learning_rate']
        )
    scaler = torch.amp.GradScaler('cuda', enabled = use_amp)

    def train_step():
        optimizer.zero_grad()

        with torch.autocast(
            device_type = device,
            dtype = torch.float16,
            enabled = use_amp
        ):
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm = config['max_grad_norm']
        )

        scaler.step(optimizer)
        scaler.update()

    for _ in range(10):
        train_step()

    if device == 'cuda':
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for _ in range(iterations):
        train_step()

    if device == 'cuda':
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    return (end_time - start_time) / iterations * 1000

manual_time = benchmark_forward(model_manual, input_ids)
sdpa_time = benchmark_forward(model_sdpa, input_ids)
speed_up = manual_time / sdpa_time

print('\nForward Benchmark')
print('Manual:', manual_time, 'ms')
print('SDPA:', sdpa_time, 'ms')
print('Speedup:', speed_up)
        
manual_train_time = benchmark_train(model_manual, input_ids, targets)
sdpa_train_time = benchmark_train(model_sdpa, input_ids, targets)
train_speed_up = manual_train_time / sdpa_train_time

print('\nTraining Benchmark')
print('Manual:', manual_train_time, 'ms')
print('SDPA:', sdpa_train_time, 'ms')
print('Speedup:', train_speed_up)

del model_manual, model_sdpa

if device == 'cuda':
    torch.cuda.empty_cache()

model_rope = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa=True,
    use_rope = True,
    tie_weights=False,
    rope_theta = rope_theta
).to(device)

model_absolute = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa=True,
    use_rope = False,
    tie_weights=False,
    rope_theta = rope_theta
).to(device)

rope_params = sum(
    p.numel()
    for p in model_rope.parameters()
    if p.requires_grad
)

absolute_params = sum(
    p.numel()
    for p in model_absolute.parameters()
    if p.requires_grad
)

saved_params = absolute_params - rope_params
reduction = (saved_params / absolute_params) * 100

rope_time = benchmark_forward(model_rope, input_ids)
absolute_time = benchmark_forward(model_absolute, input_ids)

rope_train_time = benchmark_train(model_rope, input_ids, targets)
absolute_train_time = benchmark_train(model_absolute, input_ids, targets)

print('\nPositional Encoding Comparison')
print('RoPE parameters:', rope_params)
print('Absolute parameters:', absolute_params)
print('Saved parameters:', saved_params)
print('Reduction:', reduction, '%')

print('\nPosition Forward Benchmark')
print('RoPE:', rope_time, 'ms')
print('Absolute:', absolute_time, 'ms')

print('\nPosition Training Benchmark')
print('RoPE:', rope_train_time, 'ms')
print('Absolute:', absolute_train_time, 'ms')