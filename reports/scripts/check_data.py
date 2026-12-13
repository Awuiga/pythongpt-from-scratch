"""Verify stored IDs, dataset indexing and tokenizer offline."""

import hashlib
import json
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

sys.path.insert(0, str(Path('src').resolve()))
LanguageModelDataset = import_module('dataset').LanguageModelDataset
torch.set_num_threads(2)
paths = sorted(Path('src').glob('*.py'))
assert len(paths) == 7
for path in paths:
    compile(path.read_text(encoding='utf-8'), str(path), 'exec')

config = yaml.safe_load(Path('config.yaml').read_text())
data = json.loads(Path('reports/data_audit.json').read_text())
assert config['embedding_dim'] % (config['num_heads'] * 2) == 0
assert config['seed'] == 42 and config['use_sdpa']
assert config['batches'] == 10000 and not config['tie_weights']
assert config['warmup_steps'] < config['lr_decay_steps'] == config['batches']
assert config['min_learning_rate'] < config['learning_rate']
assert config['dataset_name'] == data['dataset']
assert config['train_documents'] == data['bpe_train_documents']
assert not any(any(d.values()) for d in data['intersections'].values())
assert data['special_ids'] == {'[PAD]': 0, '[UNK]': 1, '[BOS]': 2, '[EOS]': 3}
tokenizer_path = Path('data/tokenizer.json')
tokenizer = Tokenizer.from_file(str(tokenizer_path))
assert tokenizer.get_vocab_size() == config['vocab_size'] == 8192
for token, number in data['special_ids'].items():
    assert tokenizer.token_to_id(token) == number
tests = [
    'def f(n):\n    if n:\n        return n\n\n',
    '\t# tab\r\n\tpass\r\n',
    '  # Пример\n    x = "λ"  \n',
    'def binary_search(arr, target):',
]
for text in tests:
    assert tokenizer.decode(tokenizer.encode(text).ids) == text
summary = {
    'compiled': [p.name for p in paths],
    'packages': {
        p: version(p) for p in Path('requirements.txt').read_text().split()
    },
    'tokenizer_sha256': hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest(),
    'round_trip_examples': len(tests),
    'splits': {},
}
block = config['block_size']
for split, counts in data['splits'].items():
    assert counts['documents'] == config[f'{split}_documents']
    assert sum(counts['licenses'].values()) == counts['documents']
    assert set(counts['licenses']) <= {
        'apache-2.0',
        'bsd-2-clause',
        'bsd-3-clause',
        'mit',
    }
    ids = torch.load(f'data/{split}_ids.pt', weights_only=True)
    assert ids.ndim == 1 and ids.dtype == torch.long
    assert ids.min() == counts['min_id'] >= 3
    assert ids.max() == counts['max_id'] < config['vocab_size']
    assert len(ids) == counts['tokens'] <= config[f'max_{split}_tokens']
    assert (ids == 3).sum() == counts['eos']
    assert counts['eos'] + int(ids[-1] != 3) == counts['encoded_documents']
    dataset = LanguageModelDataset(ids, block)
    size = (len(ids) - 1) // block
    assert len(dataset) == size
    for i in range(size):
        x, y = dataset[i]
        start = i * block
        assert x.shape == y.shape == (block,)
        assert torch.equal(x, ids[start : start + block])
        assert torch.equal(y, ids[start + 1 : start + block + 1])
    summary['splits'][split] = {
        'tensor_shape': list(ids.shape),
        'dtype': str(ids.dtype),
        'tensor_sha256': hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        'windows_checked': size,
        'targets': size * block,
        'unused_target_tail': len(ids) - 1 - size * block,
    }
print(summary)
Path('reports/checks.json').write_text(json.dumps(summary, indent=2) + '\n')
