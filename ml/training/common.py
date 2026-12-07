"""Training helpers shared by every model in this repo (char-level GPT, BPE GPT, ...)."""
import math

import torch


def lr_at(step: int, args) -> float:
    """Linear warm-up, then cosine decay to 10% of the peak.

    Warm-up: early gradients are noisy and Adam's statistics are empty, so big steps can
    blow the model up. Decay: near the end, small steps settle into a good minimum.
    """
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


class EarlyStopper:
    """Stop training once validation loss stops improving.

    Past that point the model is memorising the training text (train loss keeps falling,
    val loss rises), so more steps only waste compute. Every eval calls update(); it returns
    (improved, stop). improved = save a checkpoint, stop = end training.
    """

    def __init__(self, patience: int, min_delta: float = 0.0, best: float = float("inf")):
        self.patience = patience
        self.min_delta = min_delta
        self.best = best
        self.bad_evals = 0

    def update(self, val: float) -> tuple[bool, bool]:
        if val < self.best - self.min_delta:
            self.best = val
            self.bad_evals = 0
            return True, False
        self.bad_evals += 1
        return False, self.patience > 0 and self.bad_evals >= self.patience


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def gpu_dtype(device: str):
    """Which reduced precision to use for matmuls, or None for plain float32.

    bfloat16 needs an Ampere-or-newer GPU (RTX 30xx/40xx, A100, compute capability 8+).
    Older cards like Kaggle's/Colab's T4 (capability 7.5) get float16 instead. float16 has a
    much smaller range, so tiny gradients can round to zero; the GradScaler below fixes that.
    On CPU: float32 (bf16 was slower than fp32 in the CPU benchmark).
    """
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def autocast(device: str):
    dtype = gpu_dtype(device)
    if dtype is None:
        return torch.autocast("cpu", enabled=False)
    return torch.autocast("cuda", dtype=dtype)
