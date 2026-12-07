"""A small GPT (decoder-only Transformer), written out by hand.

Data flow for a batch of token ids, shape (B, T)  [B = batch, T = sequence length, C = dim]:

    ids (B,T) --embedding--> x (B,T,C) --N x Block--> x (B,T,C) --norm, head--> logits (B,T,vocab)

Each Block does two things, each wrapped in a residual connection (x = x + f(norm(x))):
  1. attention: every position gathers information from earlier positions
  2. MLP:       every position "thinks" about what it gathered, independently

This first version is the classic GPT-2 layout (learned positions, LayerNorm, GELU) because
it's the easiest to follow. The BPE model will swap in RoPE, RMSNorm and SwiGLU.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    ctx: int = 128        # max sequence length the model can see
    dim: int = 192        # width of every token vector
    layers: int = 4
    heads: int = 4        # dim must divide by heads; each head works in dim/heads dims
    dropout: float = 0.1  # randomly zero activations in training; fights overfitting on 1 MB


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.dim % cfg.heads == 0
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)   # one matmul makes Q, K and V
        self.proj = nn.Linear(cfg.dim, cfg.dim)       # mixes the heads back together
        self.drop = nn.Dropout(cfg.dropout)
        # Lower-triangular matrix: mask[i, j] = True when j <= i, i.e. "i may look at j".
        mask = torch.tril(torch.ones(cfg.ctx, cfg.ctx, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        hd = C // self.heads
        # Q = "what am I looking for", K = "what do I contain", V = "what I hand over if picked".
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B,T,C) -> (B,heads,T,hd): each head attends independently in its own subspace.
        q, k, v = (t.view(B, T, self.heads, hd).transpose(1, 2) for t in (q, k, v))

        # Score every (query i, key j) pair. Dividing by sqrt(hd) keeps the dot products
        # from growing with dimension, which would push softmax into near one-hot and kill gradients.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)                 # (B,heads,T,T)
        # Causal mask: future positions get -inf, so softmax gives them exactly 0 weight.
        att = att.masked_fill(~self.mask[:T, :T], float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))                         # each row sums to 1
        y = att @ v                                                     # weighted mix of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)                # heads back side by side
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.dim, 4 * cfg.dim),   # expand...
            nn.GELU(),                          # ...non-linearity (without it, stacked layers = one linear map)...
            nn.Linear(4 * cfg.dim, cfg.dim),   # ...project back
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # Pre-norm residuals: the "x +" path lets gradients flow straight through deep stacks.
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)  # token id -> vector ("what")
        self.pos_emb = nn.Embedding(cfg.ctx, cfg.dim)         # position -> vector ("where")
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)  # vector -> score per token
        self.head.weight = self.tok_emb.weight  # weight tying: same matrix in and out
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Small random weights (GPT-2 style). With PyTorch's default N(0,1) embeddings the
        # first loss is ~5x too high (you saw this in the benchmark: 67 instead of ~10).
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.ctx, f"sequence {T} longer than context {self.cfg.ctx}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))                                 # (B,T,vocab)
        if targets is None:
            return logits, None
        # Cross-entropy = -log(probability the model gave the correct next char), averaged
        # over all B*T positions. Untrained, every char is equally likely: loss = ln(vocab).
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        """Autoregressive sampling: predict one token, append it, repeat."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.ctx :])      # model only sees the last ctx tokens
            logits = logits[:, -1, :] / temperature         # <1 = safer/more repetitive, >1 = wilder
            if top_k is not None:                           # drop everything outside the top k
                kth = torch.topk(logits, top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
