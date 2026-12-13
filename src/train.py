import math
import random

from pathlib import Path

import numpy as np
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
learning_rate = config['learning_rate']
batches = config['batches']
max_grad_norm = config['max_grad_norm']
warmup_steps = config['warmup_steps']
min_learning_rate = config['min_learning_rate']
lr_decay_steps = config['lr_decay_steps']
seed = config['seed']
tie_weights = config['tie_weights']
use_rope = config['use_rope']
rope_theta = config['rope_theta']

checkpoint_path = Path(config['checkpoint_path'])
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(seed)

train_ids = torch.load('data/train_ids.pt', weights_only=True)
val_ids = torch.load('data/val_ids.pt', weights_only=True)

train_dataset = LanguageModelDataset(train_ids, block_size)
val_dataset = LanguageModelDataset(val_ids, block_size)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    generator=torch.Generator().manual_seed(seed),
)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa=use_sdpa,
    tie_weights=tie_weights,
    use_rope=use_rope,
    rope_theta=rope_theta,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
use_amp = device == 'cuda'
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)


def get_lr(step):
    if step <= warmup_steps:
        lr = learning_rate * (step / warmup_steps)
    elif step >= lr_decay_steps:
        return min_learning_rate
    else:
        decay_ratio = (step - warmup_steps) / (lr_decay_steps - warmup_steps)
        coeff = (1 + math.cos(math.pi * decay_ratio)) / 2
        lr = min_learning_rate + coeff * (learning_rate - min_learning_rate)
    return lr


start_step = 0
train_history = []

if checkpoint_path.exists():
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )

    train_history = checkpoint.get('train_history', [])

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_step = checkpoint['step']

    if 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

if start_step >= batches:
    raise SystemExit

model.train()
step = start_step
while step < batches:
    for input_ids, targets in train_dataloader:
        step += 1
        lr = get_lr(step)

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        input_ids = input_ids.to(device)
        targets = targets.to(device)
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
            model.parameters(), max_norm=max_grad_norm
        )

        scaler.step(optimizer)
        scaler.update()

        if step % 10 == 0:
            print('Step', step, 'Loss', loss.item(), 'Lr', lr)
            train_history.append({'step': step, 'loss': loss.item(), 'lr': lr})
        if step == batches:
            break

model.eval()
val_loss = 0.0
val_tokens = 0

with torch.no_grad():
    for input_ids, targets in val_dataloader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        with torch.autocast(
            device_type=device, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(input_ids)
            loss = criterion(
                logits.reshape(-1, vocab_size), targets.reshape(-1)
            )
            val_loss += loss.item() * targets.numel()
            val_tokens += targets.numel()
    avg_val_loss = val_loss / val_tokens
print('Avg_Val_Loss', avg_val_loss)

checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scaler_state_dict': scaler.state_dict(),
    'step': step,
    'config': config,
    'avg_val_loss': avg_val_loss,
    'train_history': train_history,
}

torch.save(checkpoint, checkpoint_path)
