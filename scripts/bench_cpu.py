"""Measure how fast this machine can train a small GPT-style model.

Run: python scripts/bench_cpu.py [--layers 6 --dim 512 --ctx 256 --batch 16 --vocab 16000]

Two measurements:
  1. Raw matrix-multiply speed (the ceiling: what the hardware can do).
  2. Full training steps (forward + backward + AdamW) on a model shaped like
     JagiLLM-50M. This is the number that matters. Training compute is
     roughly 6 * params * tokens, so tokens/sec turns into "hours per run".

The model here is a throwaway stand-in for benchmarking only; the real one
is built step by step in ml/models/.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def bench_matmul(n: int, dtype: torch.dtype, iters: int = 10) -> float:
    a = torch.randn(n, n, dtype=dtype)
    b = torch.randn(n, n, dtype=dtype)
    a @ b  # warm-up
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    dt = (time.perf_counter() - t) / iters
    return 2 * n**3 / dt / 1e9  # GFLOP/s


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.RMSNorm(dim)
        hidden = int(8 * dim / 3)  # SwiGLU: same param count as a 4*dim MLP
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, C // self.heads).unbind(2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        a, b = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * b)


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, dim: int, layers: int, heads: int, ctx: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(ctx, dim)  # stand-in for RoPE, same cost class
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        # GPT-2 style init. PyTorch's default N(0,1) embedding makes the tied
        # output layer produce huge logits, so the first loss is ~67 instead of ~ln(vocab).
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--vocab", type=int, default=16000)
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()

    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads\n")
    print("1) matmul ceiling")
    for dtype in (torch.float32, torch.bfloat16):
        print(f"   {str(dtype):15s} {bench_matmul(2048, dtype):8.0f} GFLOP/s")

    torch.manual_seed(0)
    model = TinyGPT(args.vocab, args.dim, args.layers, args.heads, args.ctx)
    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.tok.weight.numel() - model.pos.weight.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, args.vocab, (args.batch, args.ctx))
    y = torch.randint(0, args.vocab, (args.batch, args.ctx))

    print(f"\n2) training step: {args.layers}L d{args.dim} h{args.heads} ctx{args.ctx} "
          f"batch{args.batch} vocab{args.vocab}")
    print(f"   params {n_params/1e6:.1f}M total, {n_non_emb/1e6:.1f}M non-embedding")

    def step():
        loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.item()

    for _ in range(2):  # warm-up
        step()
    t = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    dt = (time.perf_counter() - t) / args.steps

    tok_s = args.batch * args.ctx / dt
    eff = 6 * n_params * tok_s / 1e12
    print(f"   {dt*1000:.0f} ms/step, {tok_s:,.0f} tokens/s, ~{eff:.2f} TFLOP/s effective "
          f"(loss {loss:.2f}, expect ~ln(vocab)={torch.log(torch.tensor(args.vocab)).item():.2f})")
    print("\n3) what that means for full runs")
    for name, tokens in [("1M (smoke test)", 1e6), ("50M (first run)", 50e6),
                         ("500M (large)", 500e6), ("1B", 1e9)]:
        h = tokens / tok_s / 3600
        print(f"   {name:18s} {h:8.1f} h" + ("   <- cloud GPU territory" if h > 24 else ""))


if __name__ == "__main__":
    main()
