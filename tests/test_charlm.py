"""Tests that catch the classic mistakes. Run: python -m pytest -q"""
import math

import torch
import torch.nn.functional as F

from ml.charlm.data import CharTokenizer, get_batch
from ml.charlm.model import GPT, GPTConfig


def tiny_model(**kw) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=20, ctx=16, dim=32, layers=2, heads=4, dropout=0.0, **kw)
    return GPT(cfg).eval()


def test_tokenizer_roundtrip():
    tok = CharTokenizer("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.vocab_size == len(set("hello world"))


def test_batch_targets_are_inputs_shifted_by_one():
    ids = torch.arange(100)
    x, y = get_batch(ids, batch_size=4, ctx=8)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_causal_mask_no_peeking_at_the_future():
    """Changing token 10 must not change the model's outputs at positions 0..9.

    If this fails, the model can "cheat" by reading the answer during training: the loss
    looks amazing, and generation is garbage.
    """
    model = tiny_model()
    a = torch.randint(0, 20, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 20
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])


def test_manual_attention_matches_pytorch_builtin():
    """Our hand-written attention must equal torch's fused scaled_dot_product_attention."""
    model = tiny_model()
    attn = model.blocks[0].attn
    x = torch.randn(2, 16, 32)
    B, T, C = x.shape
    q, k, v = attn.qkv(x).split(C, dim=2)
    q, k, v = (t.view(B, T, attn.heads, C // attn.heads).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.proj(ref.transpose(1, 2).reshape(B, T, C))
    assert torch.allclose(attn(x), ref, atol=1e-5)


def test_initial_loss_is_about_ln_vocab():
    model = tiny_model()
    x = torch.randint(0, 20, (8, 16))
    y = torch.randint(0, 20, (8, 16))  # random targets; with tied weights, y=x would be "easier"
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(20)) < 0.2


def test_can_overfit_one_batch():
    """If the model can't memorise 2 sequences, something is wired wrong."""
    model = tiny_model().train()
    x = torch.randint(0, 20, (2, 16))
    y = torch.randint(0, 20, (2, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_early_stopper_replays_the_kaggle_run():
    """Val losses from experiments/02 (big model on a T4): best at step 2000, then it only got worse."""
    from ml.charlm.train import EarlyStopper

    vals = [4.17, 2.22, 1.77, 1.61, 1.54, 1.50, 1.479, 1.478, 1.457, 1.479, 1.493, 1.513, 1.545, 1.556]
    stopper = EarlyStopper(patience=4)
    for i, v in enumerate(vals):
        improved, stop = stopper.update(v)
        if stop:
            break
    assert stopper.best == 1.457
    assert i * 250 == 3000  # stops at step 3,000 instead of running to 5,000


def test_early_stopper_off_and_min_delta():
    from ml.charlm.train import EarlyStopper

    off = EarlyStopper(patience=0)
    assert all(not off.update(v)[1] for v in [1.0, 2.0, 3.0, 4.0, 5.0])

    picky = EarlyStopper(patience=2, min_delta=0.01)
    assert picky.update(1.50) == (True, False)
    assert picky.update(1.495) == (False, False)  # better, but by less than min_delta
    assert picky.update(1.494) == (False, True)
