from pathlib import Path
import hashlib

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

dataset = load_dataset(dataset_name, split = 'train', streaming = True)
dataset = dataset.shuffle(seed = seed, buffer_size = shuffle_buffer_size)

allowed_licenses = {
    'mit',
    'apache-2.0',
    'bsd-2-clause',
    'bsd-3-clause'
}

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

for document in dataset:
    if document['license'] not in allowed_licenses:
        continue

    content = document['content']
    repo_name = document['repo_name']

    if not content or not content.strip() or not repo_name:
        continue

    split = get_split(repo_name)

    if split == 'train' and len(train_texts) < train_documents:
        train_texts.append(content)

    elif split == 'val' and len(val_texts) < val_documents:
        val_texts.append(content)

    elif split == 'test' and len(test_texts) < test_documents:
        test_texts.append(content)

    if (
        len(train_texts) >= train_documents
        and len(val_texts) >= val_documents
        and len(test_texts) >= test_documents
    ):
        break

tokenizer = Tokenizer(BPE(unk_token = '[UNK]'))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space = False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size = vocab_size,
    min_frequency = 2,
    special_tokens = ['[PAD]', '[UNK]', '[BOS]', '[EOS]'],
    initial_alphabet = ByteLevel.alphabet()
)

tokenizer.train_from_iterator(train_texts, trainer)
Path('data').mkdir(exist_ok = True)
tokenizer.save('data/tokenizer.json')

def encode_data(texts, tokenizer, max_tokens):
    ids = []
    eos_id = tokenizer.token_to_id('[EOS]')

    for text in texts:
        encoded = tokenizer.encode(text)
        ids.extend(encoded.ids)
        ids.append(eos_id)

        if max_tokens is not None and len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    ids = torch.tensor(ids, dtype = torch.long)

    return ids

train_ids = encode_data(train_texts, tokenizer, max_tokens = max_train_tokens)
torch.save(train_ids, 'data/train_ids.pt')

val_ids = encode_data(val_texts, tokenizer, max_tokens = max_val_tokens)
torch.save(val_ids, 'data/val_ids.pt')

test_ids = encode_data(test_texts, tokenizer, max_tokens = max_test_tokens)
torch.save(test_ids, 'data/test_ids.pt')

print('Vocabulary size:', tokenizer.get_vocab_size())

print('Train documents:', len(train_texts))
print('Val documents:', len(val_texts))
print('Test documents:', len(test_texts))

print('Train tokens:', len(train_ids))
print('Val tokens:', len(val_ids))
print('Test tokens:', len(test_ids))