"""Generate text with a trained BPE GPT checkpoint (the tokenizer is stored inside it).

    python -m ml.inference.generate --ckpt artifacts/gpt/ckpt.pt --prompt "Once upon a time" --temperature 0.8
"""
import argparse
import json
import tempfile
from pathlib import Path

import torch

from ml.models.gpt import GPT, GPTConfig
from ml.tokenizer.bpe import BPETokenizer


def load(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "tok.json"
        p.write_text(json.dumps(ckpt["tokenizer"]))
        tok = BPETokenizer.load(p)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval(), tok, ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="artifacts/gpt/ckpt.pt")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, tok, ckpt = load(args.ckpt)
    eot = tok.special.get("<|endoftext|>")
    print(f"# step {ckpt['step']}, val loss {ckpt['best_val']:.4f}, {model.num_params() / 1e6:.1f}M params\n")
    for i in range(args.samples):
        idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
        out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k, stop_token=eot)
        ids = [t for t in out[0].tolist() if t != eot]
        print(tok.decode(ids))
        if i < args.samples - 1:
            print("\n---\n")


if __name__ == "__main__":
    main()
