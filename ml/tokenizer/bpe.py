"""Byte-level BPE tokenizer, written from scratch (the GPT-2 / GPT-4 family of tokenizers).

Why: characters are a poor unit. "the" costs 3 predictions, and the model wastes capacity
learning to spell. BPE (byte pair encoding) learns common chunks of text from the data itself:

    1. Start from raw bytes: every text is a list of numbers 0..255 (UTF-8). Vocabulary = 256.
    2. Count every adjacent pair of tokens in the training text.
    3. The most frequent pair becomes a new token (256, 257, ...). Replace it everywhere.
    4. Repeat until the vocabulary has the size you want.

Encoding new text replays those merges in the order they were learned.

Two details that real tokenizers use and this one too:
  * Byte level: any string, any language, any emoji can be encoded. Nothing is "unknown".
  * Pre-splitting with a regex: text is first cut into words, numbers, punctuation and spaces,
    and merges never cross those boundaries. Otherwise you'd get tokens like "dog." and "dog!"
    instead of "dog" + "." (the regex is GPT-4's).

Training here is pure Python and meant for understanding; it handles a few MB in seconds to minutes.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import regex

# GPT-4 (cl100k) split pattern: contractions, words, 1-3 digit numbers, punctuation, whitespace.
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, special_tokens: list[str] | None = None):
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new token id, in learning order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._pattern = regex.compile(SPLIT_PATTERN)
        self._cache: dict[str, list[int]] = {}
        for tok in special_tokens or []:
            self.add_special(tok)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    # -- training ----------------------------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size > 256 and not self.special, "train first, then add special tokens"
        # Count each distinct chunk once with its frequency: Shakespeare has ~1M chars but only
        # ~25k distinct words, so pair counting gets ~40x cheaper.
        chunks = Counter(self._pattern.findall(text))
        words = [(list(chunk.encode("utf-8")), freq) for chunk, freq in chunks.items()]

        for new_id in range(256, vocab_size):
            pairs: Counter[tuple[int, int]] = Counter()
            for ids, freq in words:
                for a, b in zip(ids, ids[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break  # everything is already a single token
            # Ties are broken by the smaller pair, so training is deterministic.
            best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = [(merge(ids, best, new_id) if len(ids) > 1 else ids, freq) for ids, freq in words]
            if verbose and (new_id - 255) % 100 == 0:
                print(f"merge {new_id - 255}: {self.vocab[best]!r} (seen {pairs[best]:,}x)")
        self._cache.clear()

    def add_special(self, token: str) -> int:
        """Special tokens (like <|endoftext|> between documents) get ids after the merges and are
        never produced by merging, only matched literally."""
        if token not in self.special:
            self.special[token] = 256 + len(self.merges) + len(self.special)
        return self.special[token]

    # -- encoding / decoding -----------------------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this chunk, exactly like training did.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._pattern.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str) -> list[int]:
        if not self.special:
            return self.encode_ordinary(text)
        split = "(" + "|".join(regex.escape(s) for s in self.special) + ")"
        out: list[int] = []
        for part in regex.split(split, text):
            if part in self.special:
                out.append(self.special[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids: list[int]) -> str:
        inverse_special = {i: s.encode("utf-8") for s, i in self.special.items()}
        data = b"".join(inverse_special.get(i) or self.vocab[i] for i in ids)
        # A token can end in the middle of a multi-byte character; "replace" keeps decoding robust
        # when the model generates such a sequence.
        return data.decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        """Human-readable form of one token, for inspecting the vocabulary."""
        for s, j in self.special.items():
            if i == j:
                return s
        return self.vocab[i].decode("utf-8", errors="replace")

    # -- persistence -------------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        data = {
            "type": "byte-bpe",
            "pattern": SPLIT_PATTERN,
            "merges": [[a, b, i] for (a, b), i in self.merges.items()],
            "special": self.special,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text())
        assert data["type"] == "byte-bpe" and data["pattern"] == SPLIT_PATTERN
        tok = cls()
        for a, b, i in data["merges"]:  # JSON keeps list order, so merge order is preserved
            tok.merges[(a, b)] = i
            tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        tok.special = {s: int(i) for s, i in data["special"].items()}
        return tok
