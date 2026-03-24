import math

import torch
from torch import nn


def softmax(x: torch.Tensor, dim: int):
    e_x = torch.exp(x - x.amax(dim=dim, keepdim=True))
    return e_x / e_x.sum(dim=dim, keepdim=True)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor):
        return self.linear2(torch.nn.functional.gelu(self.linear1(x)))


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(num_embeddings, embedding_dim) * 0.02)

    def forward(self, x: torch.Tensor):
        return self.embed[x]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor):
        x_rms = torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + self.eps)
        return x / x_rms * self.gamma


class MultiheadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_key = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.register_buffer("mask", torch.empty(0, 0, dtype=torch.bool), persistent=False)

    def scaled_dot_product_attention(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None
    ):
        scores = torch.einsum("...qd,...kd->...qk", Q, K) / math.sqrt(Q.shape[-1])
        if mask is not None:
            scores = torch.where(mask, scores, torch.full_like(scores, -torch.inf))
        weights = softmax(scores, dim=-1)
        return torch.einsum("...qk,...kv->...qv", weights, V)

    def make_causal_mask(self, seq_len: int, device: torch.device):
        if self.mask.device != device or self.mask.shape[0] < seq_len:
            self.mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        return self.mask[:seq_len, :seq_len]

    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        Q = self.W_q(x).reshape(batch, seq_len, self.num_heads, self.d_key).transpose(1, 2)
        K = self.W_k(x).reshape(batch, seq_len, self.num_heads, self.d_key).transpose(1, 2)
        V = self.W_v(x).reshape(batch, seq_len, self.num_heads, self.d_key).transpose(1, 2)
        attn_out = self.scaled_dot_product_attention(Q, K, V, self.make_causal_mask(seq_len, x.device))
        attn_out = attn_out.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        return self.W_o(attn_out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rmsnorm_eps: float):
        super().__init__()
        self.RMSNorm1 = RMSNorm(d_model, rmsnorm_eps)
        self.RMSNorm2 = RMSNorm(d_model, rmsnorm_eps)
        self.MultiheadSelfAttention = MultiheadSelfAttention(d_model, num_heads)
        self.MLP = MLP(d_model, d_ff)

    def forward(self, x: torch.Tensor):
        x = x + self.MultiheadSelfAttention(self.RMSNorm1(x))
        x = x + self.MLP(self.RMSNorm2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        vocab_size: int,
        context_length: int,
        rmsnorm_eps: float,
    ):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.position_embedding = Embedding(context_length, d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    rmsnorm_eps=rmsnorm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.RMSNorm = RMSNorm(d_model, rmsnorm_eps)
        self.deembedding = nn.Linear(d_model, vocab_size)
        self.deembedding.weight = self.embedding.embed

    def forward(self, x: torch.Tensor):
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device)
        x = self.embedding(x) + self.position_embedding(positions)
        for layer in self.layers:
            x = layer(x)
        x = self.RMSNorm(x)
        return self.deembedding(x)
