import math

import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader
from dataset import LanguageModelDataset
from model import LanguageModel

with open('config.yaml', encoding='utf-8') as file:
    config = yaml.safe_load(file)

vocab_size = config['vocab_size']
embedding_dim = config['embedding_dim']
block_size = config['block_size']
num_heads = config['num_heads']
num_layers = config['num_layers']
use_sdpa = config['use_sdpa']
batch_size = config['batch_size']
tie_weights = config['tie_weights']
use_rope = config['use_rope']
rope_theta = config['rope_theta']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'

checkpoint = torch.load(
    config['checkpoint_path'],
    map_location = device,
    weights_only = True
)

model = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa = use_sdpa,
    tie_weights = tie_weights,
    use_rope = use_rope,
    rope_theta = rope_theta
).to(device)

test_ids = torch.load('data/test_ids.pt', weights_only = True)
test_dataset = LanguageModelDataset(test_ids, block_size)
test_dataloader = DataLoader(
    test_dataset,
    batch_size = batch_size,
    shuffle = False
)

criterion = nn.CrossEntropyLoss()
test_token = 0
test_loss = 0.0

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

with torch.no_grad():
    for input_ids, targets in test_dataloader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        with torch.autocast(
            device_type = device,
            dtype = torch.float16,
            enabled = use_amp
        ):
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
            test_loss += loss.item() * targets.numel()
            test_token += targets.numel()
    avg_test_loss = test_loss / test_token
    perplexity = math.exp(avg_test_loss)
print('avg_test_loss', avg_test_loss, 'perplexity', perplexity)