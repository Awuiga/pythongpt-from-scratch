"""Run from the project root once for each variant, with a fresh checkpoint."""

import csv
import hashlib
import json
import math
import runpy
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

sys.path.insert(0, str(Path('src').resolve()))
import model

name = sys.argv[1]
assert name in ('absolute', 'rope') and torch.cuda.is_available()
reports = Path('reports')
config_path = Path('config.yaml')
original = config_path.read_bytes()
config = (
    original.decode('utf-8')
    .replace('use_rope: true', 'use_rope: ' + str(name == 'rope').lower())
    .replace('checkpoint_rope.pt', f'checkpoint_{name}.pt')
)
cfg = yaml.safe_load(config)
assert cfg['batches'] == 10000 and cfg['seed'] == 42
assert cfg['use_sdpa'] and not cfg['tie_weights']
assert cfg['use_rope'] == (name == 'rope')
checkpoint_path = Path(cfg['checkpoint_path'])
assert checkpoint_path.name == f'checkpoint_{name}.pt'
if checkpoint_path.exists():
    raise FileExistsError(checkpoint_path)
assert (reports / 'data_audit.json').is_file()
losses, rates, updates, times = [], [], set(), []
weights = hashlib.sha256()
batches = hashlib.sha256()
samples = 0


class CheckedModel(model.LanguageModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.token_embedding.weight is not self.lm_head.weight
        for key, p in sorted(self.named_parameters()):
            if key != 'position_embeddings.weight':
                weights.update(key.encode())
                weights.update(p.detach().numpy().tobytes())
        print('Initial shared weights', weights.hexdigest())


class CheckedLoader(torch.utils.data.DataLoader):
    def __iter__(self):
        global samples
        is_train = isinstance(self.sampler, torch.utils.data.RandomSampler)
        if not times or not is_train:
            torch.cuda.synchronize()
            times.append(time.perf_counter())
        for x, y in super().__iter__():
            if is_train:
                batches.update(x.numpy().tobytes())
                batches.update(y.numpy().tobytes())
                samples += x.size(0)
            yield x, y


class CheckedLoss(torch.nn.CrossEntropyLoss):
    def forward(self, logits, targets):
        loss = super().forward(logits, targets)
        losses.append(loss.detach())
        return loss


class CheckedAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_step_post_hook(lambda *unused: updates.add(len(losses)))

    def zero_grad(self, *args, **kwargs):
        rates.append(self.param_groups[0]['lr'])
        return super().zero_grad(*args, **kwargs)


(reports / f'config_{name}.yaml').write_bytes(config.encode())
try:
    config_path.write_bytes(config.encode())
    with (
        patch.object(model, 'LanguageModel', CheckedModel),
        patch.object(torch.utils.data, 'DataLoader', CheckedLoader),
        patch.object(torch.nn, 'CrossEntropyLoss', CheckedLoss),
        patch.object(torch.optim, 'AdamW', CheckedAdamW),
    ):
        start = time.perf_counter()
        run = runpy.run_path('src/train.py', run_name='__main__')
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
finally:
    config_path.write_bytes(original)

n = cfg['batches']
values = torch.stack(losses).cpu().tolist()
assert len(rates) == n == run['step']
assert len(values) == n + len(run['val_dataloader'])
assert len(times) == 2 and all(map(math.isfinite, values))
assert all(
    int(s['step']) == len(updates) for s in run['optimizer'].state.values()
)
assert all(torch.isfinite(p).all() for p in run['model'].parameters())
assert all(
    row['loss'] == values[row['step'] - 1] for row in run['train_history']
)
with (reports / f'history_{name}.csv').open('w', newline='') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(['step', 'loss', 'lr', 'updated'])
    for i, lr in enumerate(rates, 1):
        writer.writerow([i, values[i - 1], lr, int(i in updates)])
stats = {
    'train_seconds': times[1] - times[0],
    'train_script_seconds': elapsed,
    'shared_weights_sha256': weights.hexdigest(),
    'batches_sha256': batches.hexdigest(),
    'train_tokens_seen': samples * cfg['block_size'],
    'steps': n,
    'updates': len(updates),
    'grad_scaler_skips': n - len(updates),
    'skipped_steps': sorted(set(range(1, n + 1)) - updates),
    'finite_train_losses': n,
    'finite_validation_losses': len(values) - n,
    'final_weights_finite': True,
    'last_loss': values[n - 1],
    'last_100_loss': sum(values[n - 100 : n]) / 100,
    'val_loss': run['avg_val_loss'],
    'val_targets': run['val_tokens'],
    'validation_perplexity': math.exp(run['avg_val_loss']),
    'parameters': sum(p.numel() for p in run['model'].parameters()),
}
(reports / f'train_{name}.json').write_text(
    json.dumps(stats, indent=2, allow_nan=False) + '\n'
)
print(name, stats)
