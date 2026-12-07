"""Train the modern GPT (ml/models/gpt.py) on a tokenized corpus (ml/data/prepare.py output).

    python -m ml.training.train --preset tiny --data data/tinystories --tokenizer artifacts/tok/tinystories-4096.json
    python -m ml.training.train --preset small ...   # ~12M params, GPU
    python -m ml.training.train --preset base ...    # ~27M params, the "JagiLLM-50M" target class, GPU

Same loop as ml/charlm/train.py (warm-up + cosine LR, AdamW, grad clipping, mixed precision,
best-val checkpoint, early stopping, --resume). New: data comes from a uint16 memmap, and the
step budget can be given in tokens (--tokens) instead of steps.
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml.models.gpt import GPT, GPTConfig
from ml.training.common import EarlyStopper, autocast, gpu_dtype, lr_at, pick_device

PRESETS = {
    # CPU smoke test: proves the whole pipeline in a minute or two
    "tiny": dict(layers=2, dim=128, heads=4, ctx=256, batch=16, lr=3e-3, steps=300, warmup=30,
                 eval_every=100, eval_batches=10),
    # ~12M params. A T4 handles it comfortably.
    "small": dict(layers=6, dim=384, heads=6, ctx=512, batch=32, lr=1e-3, warmup=500,
                  eval_every=500, eval_batches=40, patience=6),
    # ~27M params: the size class planned for the from-scratch track.
    "base": dict(layers=8, dim=512, heads=8, ctx=512, batch=32, lr=8e-4, warmup=1000,
                 eval_every=500, eval_batches=40, patience=6),
}


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", choices=sorted(PRESETS))
    preset = pre.parse_known_args()[0].preset

    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--data", required=True, help="folder with train.bin and val.bin")
    p.add_argument("--tokenizer", required=True, help="BPE json used to build the .bin files")
    p.add_argument("--out", default="artifacts/gpt")
    p.add_argument("--device", default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--steps", type=int, default=0, help="optimizer steps (0 = derive from --tokens)")
    p.add_argument("--tokens", type=float, default=2e8, help="training tokens if --steps is 0")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    if preset:
        p.set_defaults(**PRESETS[preset])
    args = p.parse_args()
    tokens_per_step = args.batch * args.ctx * args.grad_accum
    if not args.steps:
        args.steps = max(1, int(args.tokens // tokens_per_step))
    return args


class TokenData:
    """Random windows from a flat uint16 token file. np.memmap reads only the pages it touches,
    so a 1 GB file costs almost no RAM."""

    def __init__(self, path: Path):
        self.ids = np.memmap(path, dtype=np.uint16, mode="r")

    def __len__(self):
        return len(self.ids)

    def batch(self, batch: int, ctx: int, gen: np.random.Generator):
        starts = gen.integers(0, len(self.ids) - ctx - 1, size=batch)
        chunk = np.stack([self.ids[s : s + ctx + 1] for s in starts]).astype(np.int64)
        t = torch.from_numpy(chunk)
        return t[:, :-1], t[:, 1:]


@torch.no_grad()
def estimate_loss(model, data: dict, args) -> dict:
    model.eval()
    out = {}
    for name, d in data.items():
        gen = np.random.default_rng(0)  # same windows every eval
        losses = []
        for _ in range(args.eval_batches):
            x, y = (t.to(args.device) for t in d.batch(args.batch, args.ctx, gen))
            with autocast(args.device):
                losses.append(model(x, y)[1].item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    args = parse_args()
    args.device = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"

    tok_json = json.loads(Path(args.tokenizer).read_text())
    vocab_size = 256 + len(tok_json["merges"]) + len(tok_json["special"])
    data = {"train": TokenData(Path(args.data) / "train.bin"), "val": TokenData(Path(args.data) / "val.bin")}

    cfg = GPTConfig(vocab_size=vocab_size, ctx=args.ctx, dim=args.dim, layers=args.layers,
                    heads=args.heads, dropout=args.dropout)
    model = GPT(cfg).to(args.device)
    # Weight decay only on matrices: decaying norms' scales or embeddings' rows doesn't help.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=args.device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=gpu_dtype(args.device) == torch.float16)

    start_step, best_val = 0, float("inf")
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, best_val = ckpt["step"] + 1, ckpt["best_val"]
        rng = np.random.default_rng(args.seed + start_step)  # fresh windows after resuming
        print(f"resumed from step {ckpt['step']} (best val {best_val:.4f})")

    tokens_per_step = args.batch * args.ctx * args.grad_accum
    dev = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    print(f"device: {dev} ({str(gpu_dtype(args.device)).replace('torch.', '')})")
    print(f"data: {len(data['train']):,} train / {len(data['val']):,} val tokens | vocab {vocab_size}")
    print(f"model {model.num_params() / 1e6:.2f}M params | {asdict(cfg)}")
    print(f"{args.steps:,} steps x {tokens_per_step:,} tokens = {args.steps * tokens_per_step / 1e6:.0f}M tokens "
          f"({args.steps * tokens_per_step / len(data['train']):.2f} epochs)")
    print(f"untrained loss should be ~ln({vocab_size}) = {np.log(vocab_size):.3f}\n")

    log_path = out / "log.csv"
    new_log = not (args.resume and log_path.exists())
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "tokens", "lr", "train_loss", "val_loss", "tokens_per_s"])

    stopper = EarlyStopper(args.patience, args.min_delta, best=best_val)
    train_model = torch.compile(model) if args.compile else model
    model.train()
    t0, seen = time.perf_counter(), 0
    for step in range(start_step, args.steps):
        lr = lr_at(step, args)
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):  # several small batches = one big batch, same memory
            x, y = (t.to(args.device, non_blocking=True) for t in data["train"].batch(args.batch, args.ctx, rng))
            with autocast(args.device):
                _, loss = train_model(x, y)
            scaler.scale(loss / args.grad_accum).backward()
            seen += x.numel()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        last = step == args.steps - 1
        if step % args.eval_every == 0 or last:
            tps = seen / (time.perf_counter() - t0)
            losses = estimate_loss(model, data, args)
            gap = losses["val"] - losses["train"]
            print(f"step {step:6d} | {step * tokens_per_step / 1e6:7.1f}M tok | lr {lr:.2e} | "
                  f"train {losses['train']:.4f} | val {losses['val']:.4f} (gap {gap:+.3f}) | {tps:,.0f} tok/s",
                  flush=True)
            log.writerow([step, step * tokens_per_step, f"{lr:.6g}", f"{losses['train']:.4f}",
                          f"{losses['val']:.4f}", f"{tps:.0f}"])
            log_file.flush()
            improved, stop = stopper.update(losses["val"])
            if improved:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                            "config": asdict(cfg), "tokenizer": tok_json, "step": step, "best_val": best_val},
                           ckpt_path)
            t0, seen = time.perf_counter(), 0
            if stop:
                print(f"early stop: no val improvement for {stopper.bad_evals} evals, best {best_val:.4f}")
                break

    log_file.close()
    print(f"\nbest val loss {best_val:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
