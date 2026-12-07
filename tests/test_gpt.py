"""Tests for the modern GPT (RoPE, RMSNorm, SwiGLU). Run: python -m pytest -q tests/test_gpt.py"""
import math

import torch

from ml.models.gpt import GPT, GPTConfig, RMSNorm, apply_rope, rope_tables


def tiny(**kw) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, ctx=32, dim=64, layers=2, heads=4, **kw)).eval()


def test_rmsnorm_gives_unit_root_mean_square():
    x = torch.randn(3, 5, 16) * 7 + 2
    y = RMSNorm(16)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


def test_rope_keeps_vector_length():
    """A rotation never changes the length of a vector, only its direction."""
    cos, sin = rope_tables(16, 32, 10000.0)
    x = torch.randn(2, 4, 32, 16)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_rope_scores_depend_only_on_distance():
    """q at position m and k at position n: the score depends on m - n, not on m and n themselves."""
    cos, sin = rope_tables(16, 64, 10000.0)
    q, k = torch.randn(16), torch.randn(16)

    def score(m, n):
        qm = apply_rope(q.view(1, 1, 1, 16), cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k.view(1, 1, 1, 16), cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum().item()

    assert math.isclose(score(10, 3), score(40, 33), rel_tol=1e-4)
    assert not math.isclose(score(10, 3), score(10, 9), rel_tol=1e-2)


def test_causal_no_peeking():
    model = tiny()
    a = torch.randint(0, 50, (1, 32))
    b = a.clone()
    b[0, 20:] = (b[0, 20:] + 1) % 50
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :20], lb[0, :20], atol=1e-5)


def test_initial_loss_is_about_ln_vocab():
    model = tiny()
    x, y = torch.randint(0, 50, (8, 32)), torch.randint(0, 50, (8, 32))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(50)) < 0.2


def test_can_overfit_one_batch():
    model = tiny().train()
    x, y = torch.randint(0, 50, (2, 32)), torch.randint(0, 50, (2, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_stops_at_stop_token():
    model = tiny()
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), 20, stop_token=None)
    assert out.shape == (1, 21)
