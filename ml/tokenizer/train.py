"""Train the BPE tokenizer and report how well it compresses held-out text.

    python -m ml.tokenizer.train --data data/tinyshakespeare/input.txt --vocab 1024 --out artifacts/tok/shakespeare-1024.json

Compression = characters per token on text the tokenizer did NOT train on (last 10%).
Higher is better: the model then sees more text per context window and per training step.
"""
import argparse
import time
from pathlib import Path

from ml.tokenizer.bpe import BPETokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--out", required=True)
    p.add_argument("--max-chars", type=int, default=0, help="train on at most this many characters (0 = all)")
    p.add_argument("--heldout", help="separate file to measure compression on (default: last 10%% of --data)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.max_chars:
        # Read only the first N characters: loading a multi-GB corpus as one Python string (plus
        # slices of it) is what got the first TinyStories run killed for running out of memory.
        with open(args.data, encoding="utf-8") as f:
            train_text = f.read(args.max_chars)
        held_out = Path(args.heldout).read_text(encoding="utf-8") if args.heldout else None
        assert held_out is not None, "--max-chars needs --heldout"
    else:
        text = Path(args.data).read_text(encoding="utf-8")
        split = int(len(text) * 0.9)
        train_text, held_out = text[:split], text[split:]
        if args.heldout:
            held_out = Path(args.heldout).read_text(encoding="utf-8")

    tok = BPETokenizer()
    t0 = time.perf_counter()
    tok.train(train_text, args.vocab - 1, verbose=args.verbose)  # -1: room for <|endoftext|>
    tok.add_special("<|endoftext|>")
    secs = time.perf_counter() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)

    t0 = time.perf_counter()
    ids = tok.encode(held_out)
    enc_secs = time.perf_counter() - t0
    assert tok.decode(ids) == held_out, "roundtrip failed"

    longest = sorted(range(256, 256 + len(tok.merges)), key=lambda i: -len(tok.vocab[i]))[:12]
    print(f"vocab {tok.vocab_size} | trained on {len(train_text):,} chars in {secs:.1f}s -> {out}")
    print(f"held-out: {len(held_out):,} chars -> {len(ids):,} tokens = {len(held_out) / len(ids):.2f} chars/token "
          f"(encode {len(held_out) / enc_secs / 1e6:.2f}M chars/s)")
    print("first merges:", [tok.token_str(i) for i in range(256, 268)])
    print("longest tokens:", [tok.token_str(i) for i in longest])


if __name__ == "__main__":
    main()
