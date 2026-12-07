"""Character tokenizer and next-token batches.

A language model only ever learns one thing: given tokens [t0..tn], predict t(n+1).
Here a "token" is a single character, so the tokenizer is just a lookup table.
The BPE step later replaces this file; the model and training loop barely change.
"""
from pathlib import Path

import torch


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))                     # the vocabulary, e.g. 65 chars
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)

    # Saved inside the checkpoint so generation uses exactly the training vocabulary.
    def state_dict(self) -> dict:
        return {"chars": self.chars}

    @classmethod
    def from_state_dict(cls, state: dict) -> "CharTokenizer":
        tok = cls("")
        tok.chars = state["chars"]
        tok.stoi = {c: i for i, c in enumerate(tok.chars)}
        return tok


def load_splits(path: Path, val_fraction: float = 0.1):
    """Whole file -> one long tensor of token ids, split 90/10 by position.

    Splitting by position (not randomly) matters: random lines would leak near-duplicate
    context between train and val and make validation loss look better than it is.
    """
    text = Path(path).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n_val = int(len(ids) * val_fraction)
    return tok, ids[:-n_val], ids[-n_val:]


def get_batch(ids: torch.Tensor, batch_size: int, ctx: int, gen: torch.Generator | None = None):
    """Pick `batch_size` random windows of length ctx+1.

    x = window[:-1], y = window[1:]  ->  y[i] is the character that follows x[..i].
    One window therefore gives `ctx` training examples at once (one per position),
    which is why causal masking in the model is essential: position i must not see i+1.
    """
    starts = torch.randint(len(ids) - ctx - 1, (batch_size,), generator=gen)
    x = torch.stack([ids[s : s + ctx] for s in starts])
    y = torch.stack([ids[s + 1 : s + ctx + 1] for s in starts])
    return x, y
