from pathlib import Path
import hashlib
import json
from collections import Counter
from itertools import combinations

import torch
import yaml

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

with open('config.yaml', encoding='utf-8') as file:
    config = yaml.safe_load(file)

dataset_name = config['dataset_name']
vocab_size = config['vocab_size']
seed = config['seed']
shuffle_buffer_size = config['shuffle_buffer_size']
train_documents = config['train_documents']
val_documents = config['val_documents']
test_documents = config['test_documents']
max_train_tokens = config['max_train_tokens']
max_val_tokens = config['max_val_tokens']
max_test_tokens = config['max_test_tokens']

revision = '35a59fb025bc0a102f7d96eac09d145b896d487b'
dataset = load_dataset(
    dataset_name, revision=revision, split='train', streaming=True
)
dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

allowed_licenses = {'mit', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause'}


def get_split(repo_name):
    repo_hash = hashlib.sha256(repo_name.encode('utf-8')).hexdigest()
    bucket = int(repo_hash, 16) % 100

    if bucket < 90:
        return 'train'
    elif bucket < 95:
        return 'val'
    else:
        return 'test'


train_texts = []
val_texts = []
test_texts = []
texts = {'train': train_texts, 'val': val_texts, 'test': test_texts}
limits = {
    'train': train_documents,
    'val': val_documents,
    'test': test_documents,
}
repos = {key: set() for key in texts}
hashes = {key: set() for key in texts}
licenses = {key: Counter() for key in texts}
excluded = Counter()
special_tokens = ['[PAD]', '[UNK]', '[BOS]', '[EOS]']

for document in dataset:
    license_id = (document['license'] or '').strip().lower()
    if license_id not in allowed_licenses:
        excluded['license'] += 1
        continue

    content = document['content']
    repo_name = (document['repo_name'] or '').strip().casefold()

    if not content or not content.strip() or not repo_name:
        excluded['empty'] += 1
        continue

    split = get_split(repo_name)
    if len(texts[split]) >= limits[split]:
        excluded['full'] += 1
        continue
    if any(token in content for token in special_tokens):
        excluded['literal_special_token'] += 1
        continue
    digest = hashlib.sha256(content.encode('utf-8')).digest()
    if any(digest in values for values in hashes.values()):
        excluded['duplicate'] += 1
        continue
    repos[split].add(repo_name)
    hashes[split].add(digest)
    licenses[split][license_id] += 1
    texts[split].append(content)

    if (
        len(train_texts) >= train_documents
        and len(val_texts) >= val_documents
        and len(test_texts) >= test_documents
    ):
        break

audit = {
    'dataset': dataset_name,
    'revision': revision,
    'excluded': excluded,
    'intersections': {},
    'splits': {},
    'bpe_train_documents': len(train_texts),
}
for a, b in combinations(texts, 2):
    overlap = {
        'repositories': len(repos[a] & repos[b]),
        'contents': len(hashes[a] & hashes[b]),
    }
    if any(overlap.values()):
        raise ValueError('Split overlap')
    audit['intersections'][a + '_' + b] = overlap
if any(len(texts[key]) != limits[key] for key in texts):
    raise ValueError('Not enough documents')
print('Selected documents:', limits)

tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=2,
    special_tokens=special_tokens,
    initial_alphabet=ByteLevel.alphabet(),
)

tokenizer.train_from_iterator(train_texts, trainer)
Path('data').mkdir(exist_ok=True)
tokenizer.save('data/tokenizer.json')
audit['special_ids'] = {t: tokenizer.token_to_id(t) for t in special_tokens}
sample = 'def f():\r\n\tpass\n    # test\n\n'
if tokenizer.decode(tokenizer.encode(sample).ids) != sample:
    raise ValueError('Whitespace round trip failed')
audit['whitespace_round_trip'] = True
audit['vocab_size'] = tokenizer.get_vocab_size()
if tokenizer.get_vocab_size() != vocab_size:
    raise ValueError('Unexpected vocabulary size')


def encode_data(texts, tokenizer, max_tokens, split):
    ids = []
    eos_id = tokenizer.token_to_id('[EOS]')

    for count, text in enumerate(texts, 1):
        encoded = tokenizer.encode(text)
        if tokenizer.decode(encoded.ids) != text:
            raise ValueError('Document round trip failed')
        ids.extend(encoded.ids)
        ids.append(eos_id)

        if max_tokens is not None and len(ids) >= max_tokens:
            break
    ids = torch.tensor(ids[:max_tokens], dtype=torch.long)
    eos = int((ids == eos_id).sum())
    if eos != count - int(ids[-1] != eos_id):
        raise ValueError('Unexpected EOS count')
    if ids.min() < eos_id or ids.max() >= vocab_size:
        raise ValueError('Unexpected token ID')
    audit['splits'][split] = {
        'documents': len(texts),
        'repositories': len(repos[split]),
        'licenses': licenses[split],
        'tokens': len(ids),
        'encoded_documents': count,
        'eos': eos,
        'min_id': int(ids.min()),
        'max_id': int(ids.max()),
        'round_trips': count,
    }

    return ids


train_ids = encode_data(train_texts, tokenizer, max_train_tokens, 'train')
torch.save(train_ids, 'data/train_ids.pt')

val_ids = encode_data(val_texts, tokenizer, max_val_tokens, 'val')
torch.save(val_ids, 'data/val_ids.pt')

test_ids = encode_data(test_texts, tokenizer, max_test_tokens, 'test')
torch.save(test_ids, 'data/test_ids.pt')
Path('reports').mkdir(exist_ok=True)
with open('reports/data_audit.json', 'w', encoding='utf-8') as file:
    json.dump(audit, file, indent=2)

print('Vocabulary size:', tokenizer.get_vocab_size())

print('Train documents:', len(train_texts))
print('Val documents:', len(val_texts))
print('Test documents:', len(test_texts))

print('Train tokens:', len(train_ids))
print('Val tokens:', len(val_ids))
print('Test tokens:', len(test_ids))
