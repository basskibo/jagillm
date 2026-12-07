"""Train the character-level GPT.

    python -m ml.charlm.train                       # defaults: ~1M params, 3000 steps
    python -m ml.charlm.train --resume              # continue from the last checkpoint
    python -m ml.charlm.train --patience 4          # stop after 4 evals (1,000 steps) without val improvement
    python -m ml.charlm.train --steps 200 --eval-every 50   # quick smoke test
    python -m ml.charlm.train --preset big --out artifacts/charlm-big   # ~10.7M params, meant for a GPU

One training step:
    1. take a random batch of text windows                     (data)
    2. forward pass: predict the next char at every position   -> loss
    3. backward pass: autograd computes d(loss)/d(every weight)
    4. optimizer step: nudge every weight against its gradient
Repeat thousands of times. Every --eval-every steps, measure loss on text the model never
trains on (validation). Train loss falling while val loss rises = memorising, not learning.
"""
import argparse
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ml.charlm.data import get_batch, load_splits
from ml.charlm.model import GPT, GPTConfig


# Named configurations. CLI flags still override them, e.g. --preset big --steps 2000.
PRESETS = {
    # nanoGPT's shakespeare_char setup: 6x384, ctx 256, ~10.7M params. ~15 h on my CPU, minutes on a GPU.
    # patience=4: on Kaggle it peaked at step 2,000 and only overfit afterwards (experiments/02).
    "big": dict(layers=6, dim=384, heads=6, ctx=256, dropout=0.2, batch=64, lr=1e-3, steps=5000, warmup=200,
                patience=4),
}


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", choices=sorted(PRESETS))
    preset = pre.parse_known_args()[0].preset

    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (GPU, PyTorch 2+)")
    p.add_argument("--data", default="data/tinyshakespeare/input.txt")
    p.add_argument("--out", default="artifacts/charlm")
    p.add_argument("--ctx", type=int, default=128)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: stop after this many evals without val improvement (0 = off)")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="early stopping: val must drop by more than this to count as an improvement")
    if preset:
        p.set_defaults(**PRESETS[preset])
    return p.parse_args()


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


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, args) -> dict:
    model.eval()  # turns dropout off so the measurement is deterministic
    out = {}
    for name, ids in (("train", train_ids), ("val", val_ids)):
        gen = torch.Generator().manual_seed(0)  # same batches every eval -> comparable numbers
        losses = []
        for _ in range(args.eval_batches):
            x, y = (t.to(args.device) for t in get_batch(ids, args.batch, args.ctx, gen))
            with autocast(args.device):
                losses.append(model(x, y)[1].item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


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


def main():
    args = parse_args()
    args.device = pick_device(args.device)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"

    tok, train_ids, val_ids = load_splits(args.data)
    cfg = GPTConfig(vocab_size=tok.vocab_size, ctx=args.ctx, dim=args.dim,
                    layers=args.layers, heads=args.heads, dropout=args.dropout)
    model = GPT(cfg).to(args.device)
    # AdamW: Adam (per-weight adaptive step sizes) + weight decay (pulls weights toward 0).
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.1)
    # GradScaler: multiplies the loss before backward so float16 gradients don't underflow to 0,
    # then divides them back before the optimizer step. Does nothing unless we train in float16.
    scaler = torch.amp.GradScaler("cuda", enabled=gpu_dtype(args.device) == torch.float16)

    start_step, best_val = 0, float("inf")
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])  # Adam's running averages matter too
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_step, best_val = ckpt["step"] + 1, ckpt["best_val"]
        torch.set_rng_state(ckpt["rng"].cpu())
        print(f"resumed from step {ckpt['step']} (best val {best_val:.4f})")

    if args.device == "cuda":
        print(f"device: {torch.cuda.get_device_name()} ({str(gpu_dtype(args.device)).replace('torch.', '')})")
    else:
        print("device: cpu")
    print(f"{len(train_ids):,} train / {len(val_ids):,} val chars, vocab {tok.vocab_size}")
    print(f"model {model.num_params()/1e6:.2f}M params | {asdict(cfg)}")
    print(f"untrained loss should be ~ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}\n")

    log_path = out / "log.csv"
    new_log = not (args.resume and log_path.exists())
    stopper = EarlyStopper(args.patience, args.min_delta, best=best_val)
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "lr", "train_loss", "val_loss", "tokens_per_s"])

    train_model = torch.compile(model) if args.compile else model  # first steps are slow while it compiles
    model.train()
    t0, tokens = time.perf_counter(), 0
    for step in range(start_step, args.steps):
        lr = lr_at(step, args)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = (t.to(args.device, non_blocking=True) for t in get_batch(train_ids, args.batch, args.ctx))
        with autocast(args.device):
            _, loss = train_model(x, y)
        opt.zero_grad(set_to_none=True)  # gradients accumulate by default; clear last step's
        scaler.scale(loss).backward()
        scaler.unscale_(opt)  # back to real gradient sizes before clipping
        # Clip: if one bad batch gives a huge gradient, scale it down instead of wrecking weights.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)  # skips the step if float16 overflowed to inf/nan
        scaler.update()
        tokens += x.numel()

        last = step == args.steps - 1
        if step % args.eval_every == 0 or last:
            tps = tokens / (time.perf_counter() - t0)
            losses = estimate_loss(model, train_ids, val_ids, args)
            gap = losses["val"] - losses["train"]
            print(f"step {step:5d} | lr {lr:.2e} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} (gap {gap:+.3f}) | {tps:,.0f} tok/s")
            log.writerow([step, f"{lr:.6g}", f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{tps:.0f}"])
            log_file.flush()
            improved, stop = stopper.update(losses["val"])
            if improved:  # keep the checkpoint that generalises best
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                            "config": asdict(cfg), "tokenizer": tok.state_dict(), "step": step,
                            "best_val": best_val, "rng": torch.get_rng_state(),
                            "scaler": scaler.state_dict()}, ckpt_path)
            t0, tokens = time.perf_counter(), 0
            if stop:
                print(f"early stop: val hasn't improved for {stopper.bad_evals} evals "
                      f"({stopper.bad_evals * args.eval_every} steps), best {best_val:.4f}")
                break

    log_file.close()
    print(f"\nbest val loss {best_val:.4f} -> {ckpt_path}")
    print("sample:  python -m ml.charlm.generate --prompt 'ROMEO:'")


if __name__ == "__main__":
    main()
