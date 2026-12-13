"""Compare all parameter gradients on a short, fixed FP32 batch."""

import json
import sys
from importlib import import_module
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path('src').resolve()))
LanguageModel = import_module('model').LanguageModel
config = yaml.safe_load(Path('config.yaml').read_bytes())
torch.set_num_threads(1)
torch.manual_seed(config['seed'])
vocab_size = config['vocab_size']
block_size = config['block_size']
ids = torch.load('data/train_ids.pt', weights_only=True)[:36].view(2, 18)
x, y = ids[:, :-1], ids[:, 1:]
report = {
    'device': 'cpu',
    'precision': 'FP32',
    'input_shape': list(x.shape),
    'logits_shape': [*x.shape, vocab_size],
    'atol': 1e-5,
    'rtol': 0.0,
    'results': {},
}
for use_rope in (False, True):
    pair = []
    for use_sdpa in (False, True):
        torch.manual_seed(config['seed'])
        model = LanguageModel(
            vocab_size,
            config['embedding_dim'],
            block_size,
            config['num_heads'],
            config['num_layers'],
            use_sdpa=use_sdpa,
            tie_weights=config['tie_weights'],
            use_rope=use_rope,
            rope_theta=config['rope_theta'],
        )
        assert model(x[:, :1]).shape == (2, 1, vocab_size)
        logits = model(x)
        assert list(logits.shape) == report['logits_shape']
        assert torch.isfinite(logits).all()
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        pair.append(model)
    differences = []
    for a, b in zip(*[m.parameters() for m in pair], strict=True):
        assert torch.equal(a, b)
        differences.append((a.grad - b.grad).abs().max().item())
    assert max(differences) <= report['atol']
    report['results']['rope' if use_rope else 'absolute'] = {
        'gradient_tensors_compared': len(differences),
        'max_abs_error': max(differences),
        'finite': True,
    }
print(report)
Path('reports/gradients.json').write_text(json.dumps(report, indent=2) + '\n')
