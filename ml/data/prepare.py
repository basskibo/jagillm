"""Tokenize a text corpus once and store the token ids as a flat binary file.

    python -m ml.data.prepare --tokenizer artifacts/tok/tinystories-4096.json \
        --train data/tinystories/train.txt --valid data/tinystories/valid.txt --out data/tinystories

Why a binary file: training reads random windows millions of times. Re-tokenizing text every
time would dominate the run; a numpy memmap of uint16 ids is read straight from disk, costs
2 bytes per token and works for any vocabulary below 65,536.

Documents (stories) are separated by the <|endoftext|> token, so the model learns where one
story ends and the next begins.
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ml.tokenizer.bpe import BPETokenizer

EOT = "<|endoftext|>"
_tok: BPETokenizer | None = None


def _init(tok_path: str):
    global _tok
    _tok = BPETokenizer.load(tok_path)


def _encode_docs(docs: list[str]) -> np.ndarray:
    eot = _tok.special[EOT]
    ids: list[int] = []
    for doc in docs:
        ids.extend(_tok.encode_ordinary(doc))
        ids.append(eot)
    return np.array(ids, dtype=np.uint16)


def doc_batches(src: Path, max_chars: int = 0, batch_docs: int = 2000, read_chars: int = 32_000_000):
    """Yield lists of documents while reading the file in 32M-char pieces, so a multi-GB corpus
    never sits in memory as one string. A story cut in half at a piece boundary is carried over."""
    carry, read_total, batch = "", 0, []
    with open(src, encoding="utf-8") as f:
        while True:
            piece = f.read(read_chars)
            if max_chars:
                piece = piece[: max(0, max_chars - read_total)]
            read_total += len(piece)
            if not piece:
                parts, carry = [carry], ""
            else:
                parts = (carry + piece).split(EOT)
                carry = parts.pop()  # last part may be incomplete
            for d in parts:
                if d.strip():
                    batch.append(d.strip())
                    if len(batch) == batch_docs:
                        yield batch
                        batch = []
            if not piece:
                break
    if batch:
        yield batch


def encode_file(src: Path, dst: Path, tok_path: str, workers: int, max_chars: int = 0) -> int:
    t0 = time.perf_counter()
    n_tokens = n_docs = 0
    with Pool(workers, initializer=_init, initargs=(tok_path,)) as pool, open(dst, "wb") as f:
        # imap keeps document order and pulls batches lazily from the generator
        for i, arr in enumerate(pool.imap(_encode_docs, doc_batches(src, max_chars), chunksize=2)):
            arr.tofile(f)
            n_tokens += len(arr)
            n_docs += int((arr == _eot_id(tok_path)).sum())
            if i % 100 == 0:
                print(f"  {dst.name}: {n_docs:,} docs, {n_tokens:,} tokens, {time.perf_counter() - t0:.0f}s", flush=True)
    secs = time.perf_counter() - t0
    print(f"{src.name}: {n_docs:,} docs -> {n_tokens:,} tokens in {secs:.0f}s -> {dst}")
    return n_tokens


_eot_cache: dict[str, int] = {}


def _eot_id(tok_path: str) -> int:
    if tok_path not in _eot_cache:
        _eot_cache[tok_path] = BPETokenizer.load(tok_path).special[EOT]
    return _eot_cache[tok_path]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-chars", type=int, default=0, help="only the first N chars of train (0 = all)")
    args = p.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 65536 and EOT in tok.special
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encode_file(Path(args.valid), out / "val.bin", args.tokenizer, args.workers)
    encode_file(Path(args.train), out / "train.bin", args.tokenizer, args.workers, args.max_chars)


if __name__ == "__main__":
    main()
