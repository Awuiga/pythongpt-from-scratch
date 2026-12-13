"""Verify the paired runs and evaluate both frozen checkpoints."""

import csv
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path('src').resolve()))
reports = Path('reports')
config_path = Path('config.yaml')
original = config_path.read_bytes()


def read(name):
    return json.loads((reports / name).read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


checks = read('checks.json')
metrics = {}
for name in ('absolute', 'rope'):
    stats = read(f'train_{name}.json')
    with (reports / f'history_{name}.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == stats['steps'] == 10000
    assert sum(int(x['updated']) for x in rows) == stats['updates']
    assert all(math.isfinite(float(x['loss'])) for x in rows)
    stats['lr_sha256'] = hashlib.sha256(
        '\n'.join(x['lr'] for x in rows).encode()
    ).hexdigest()
    config = yaml.safe_load((reports / f'config_{name}.yaml').read_bytes())
    assert config['use_rope'] == (name == 'rope')
    assert config['checkpoint_path'] == f'data/checkpoint_{name}.pt'
    stats['checkpoint_sha256'] = sha(Path(config['checkpoint_path']))
    stats['config'] = config
    metrics[name] = stats

a, b = metrics.values()
diff = [k for k in a['config'] if a['config'][k] != b['config'][k]]
assert set(diff) == {'use_rope', 'checkpoint_path'}
for key in (
    'shared_weights_sha256',
    'batches_sha256',
    'lr_sha256',
    'train_tokens_seen',
    'val_targets',
):
    assert a[key] == b[key], key
assert a['val_targets'] == checks['splits']['val']['targets']
assert a['checkpoint_sha256'] != b['checkpoint_sha256']
assert sha(Path('data/tokenizer.json')) == checks['tokenizer_sha256']

for name, stats in metrics.items():
    try:
        config_path.write_bytes((reports / f'config_{name}.yaml').read_bytes())
        with torch.no_grad():
            run = runpy.run_path('src/evaluate.py', run_name='__main__')
        assert run['checkpoint']['config'] == stats['config']
        assert run['checkpoint']['avg_val_loss'] == stats['val_loss']
        assert run['checkpoint']['step'] == stats['steps']
        assert run['test_token'] == checks['splits']['test']['targets']
        assert math.isfinite(run['perplexity'])
        stats.update(
            test_loss=run['avg_test_loss'],
            test_targets=run['test_token'],
            perplexity=run['perplexity'],
        )
        del run
    finally:
        config_path.write_bytes(original)
metrics['rope_minus_absolute'] = {
    k: b[k] - a[k]
    for k in (
        'last_100_loss',
        'val_loss',
        'test_loss',
        'perplexity',
        'train_seconds',
        'parameters',
    )
}
(reports / 'metrics.json').write_text(
    json.dumps(metrics, indent=2, allow_nan=False) + '\n'
)
print('All paired checks passed', metrics['rope_minus_absolute'])
