import torch
import torch.nn.functional as F
import yaml

from tokenizers import Tokenizer
from model import LanguageModel

with open('config.yaml', encoding='utf-8') as file:
    config = yaml.safe_load(file)

vocab_size = config['vocab_size']
embedding_dim = config['embedding_dim']
block_size = config['block_size']
num_heads = config['num_heads']
num_layers = config['num_layers']
use_sdpa = config['use_sdpa']
max_new_tokens = config['max_new_tokens']
batch_size = config['batch_size']
learning_rate = config['learning_rate']
batches = config['batches']
max_grad_norm = config['max_grad_norm']
warmup_steps = config['warmup_steps']
min_learning_rate = config['min_learning_rate']
lr_decay_steps = config['lr_decay_steps']
seed = config['seed']
temperature = config['temperature']
top_k = config['top_k']
tie_weights = config['tie_weights']
use_rope = config['use_rope']
rope_theta = config['rope_theta']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(seed)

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

checkpoint = torch.load(
    config['checkpoint_path'],
    map_location = device,
    weights_only = True
)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

tokenizer = Tokenizer.from_file('data/tokenizer.json')

prompt = 'def fibonacci(n):\n'
prompt_id = tokenizer.encode(prompt).ids
input_ids = torch.tensor(prompt_id, dtype = torch.long, device = device).unsqueeze(0)
eos_id = tokenizer.token_to_id('[EOS]')

with torch.no_grad():
    for token in range(max_new_tokens):
        input_context = input_ids[:, -block_size:]
        logits = model(input_context)
        logits = logits[:, -1, :]
        new_logits = logits / temperature
        value, _ = torch.topk(new_logits, k = top_k)
        threshold = value[:, -1:]
        new_logits = new_logits.masked_fill(new_logits < threshold, float('-inf'))
        probs = F.softmax(new_logits, dim = -1)
        next_token = torch.multinomial(probs, num_samples = 1)
        input_ids = torch.cat([input_ids, next_token], dim = -1)
        if next_token.item() == eos_id:
            break
input_ids = input_ids.squeeze(0)
input_ids = input_ids.tolist()
generated_text = tokenizer.decode(input_ids)
print(generated_text)
