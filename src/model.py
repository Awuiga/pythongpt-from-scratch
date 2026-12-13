import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class RotaryEmbedding(nn.Module):
    def __init__(self, head_size, rope_theta):
        super().__init__()

        self.head_size = head_size
        inv_freq = 1.0 / (
            rope_theta **(
                torch.arange(0, head_size, 2, dtype = torch.float32) / head_size
            )
        )

        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x):
        B, H, T, D = x.shape
        position = torch.arange(T, device = x.device, dtype = torch.float32)
        angles = torch.outer(position, self.inv_freq)

        cos = torch.cos(angles)
        sin = torch.sin(angles)

        x_even = x[..., ::2]
        x_odd = x[..., 1::2]

        cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        out = torch.stack([rotated_even, rotated_odd], dim = -1)
        out = out.flatten(-2)

        return out

class VectorizedMultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        use_rope,
        rope_theta
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.query = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
            )
        self.key = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.value = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.projection = nn.Linear(embedding_dim, embedding_dim)
        self.use_rope = use_rope

        if self.use_rope:
            self.rope = RotaryEmbedding(self.head_size, rope_theta)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.reshape(B, T, self.num_heads, self.head_size)
        k = k.reshape(B, T, self.num_heads, self.head_size)
        v = v.reshape(B, T, self.num_heads, self.head_size)

        q = q.transpose(2, 1)
        k = k.transpose(2, 1)
        v = v.transpose(2, 1)

        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)
        scores = (q @ (k.transpose(-1, -2))) / math.sqrt(self.head_size)
        square_tensor = torch.ones(T, T, device = x.device)
        mask = torch.tril(square_tensor)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim = -1)
        out = weights @ v
        out = out.transpose(2, 1)
        out = out.reshape(B, T, C)
        out = self.projection(out)
        return out

class SDPAMultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        use_rope,
        rope_theta
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.query = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
            )
        self.key = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.value = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.projection = nn.Linear(embedding_dim, embedding_dim)

        self.use_rope = use_rope

        if self.use_rope:
            self.rope = RotaryEmbedding(self.head_size, rope_theta)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.reshape(B, T, self.num_heads, self.head_size)
        k = k.reshape(B, T, self.num_heads, self.head_size)
        v = v.reshape(B, T, self.num_heads, self.head_size)

        q = q.transpose(2, 1)
        k = k.transpose(2, 1)
        v = v.transpose(2, 1)

        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(2, 1)
        out = out.reshape(B, T, C)
        out = self.projection(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.fc1 = nn.Linear(embedding_dim, embedding_dim * 4)
        self.fc2 = nn.Linear(embedding_dim * 4, embedding_dim)

    def forward(self, x):
        fc1 = self.fc1(x)
        fc_gelu = F.gelu(fc1)
        fc2 = self.fc2(fc_gelu)
        return fc2

class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        use_sdpa,
        use_rope,
        rope_theta
    ):
        super().__init__()

        if use_sdpa:
            self.attention = SDPAMultiHeadAttention(
                embedding_dim,
                num_heads,
                use_rope,
                rope_theta
            )
        else:
            self.attention = VectorizedMultiHeadAttention(
                embedding_dim,
                num_heads,
                use_rope,
                rope_theta
            )
        self.ffn = FeedForward(embedding_dim)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class LanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        block_size,
        num_heads,
        num_layers,
        use_sdpa=True,
        tie_weights=False,
        use_rope=True,
        rope_theta=10000.0
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.use_rope = use_rope

        if not self.use_rope:
            self.position_embeddings = nn.Embedding(block_size, embedding_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                use_sdpa,
                use_rope,
                rope_theta
            )
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids):
        B, T = input_ids.shape
        x = self.token_embedding(input_ids)

        if not self.use_rope:
            positions = torch.arange(T, device = input_ids.device)
            position_embeddings = self.position_embeddings(positions)
            x = x + position_embeddings
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits