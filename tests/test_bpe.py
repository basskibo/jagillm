"""BPE tokenizer tests. Run: python -m pytest -q tests/test_bpe.py"""
from ml.tokenizer.bpe import BPETokenizer, merge

SAMPLE = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
""" * 20


def test_merge_replaces_every_occurrence():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]
    assert merge([1, 1, 1], (1, 1), 7) == [7, 1]  # non-overlapping, left to right


def test_first_merge_is_the_most_frequent_pair():
    tok = BPETokenizer()
    tok.train("aaab aaab aaab", vocab_size=257)
    # "aaab" -> bytes a,a,a,b: pair (a,a) appears 2x per word, (a,b) 1x
    (pair, new_id), = tok.merges.items()
    assert pair == (ord("a"), ord("a")) and new_id == 256
    assert tok.vocab[256] == b"aa"


def test_roundtrip_any_text_even_unseen_characters():
    tok = BPETokenizer()
    tok.train(SAMPLE, vocab_size=320)
    for text in [SAMPLE, "Ćao, šta ima? Đak žuri. 你好 🚀", "", "   \n\n\t x", "numbers 1234567"]:
        assert tok.decode(tok.encode(text)) == text


def test_training_compresses_the_text():
    tok = BPETokenizer()
    tok.train(SAMPLE, vocab_size=400)
    n_bytes = len(SAMPLE.encode())
    n_tokens = len(tok.encode(SAMPLE))
    assert n_tokens < n_bytes / 2.5  # this repetitive sample compresses a lot


def test_merges_do_not_cross_word_boundaries():
    tok = BPETokenizer()
    tok.train("dog. dog! dog? " * 50, vocab_size=300)
    for i in range(256, 256 + len(tok.merges)):
        s = tok.token_str(i)
        assert not ("dog" in s and any(c in s for c in ".!?")), s


def test_special_tokens_are_single_ids_and_survive_roundtrip():
    tok = BPETokenizer()
    tok.train(SAMPLE, vocab_size=300)
    eot = tok.add_special("<|endoftext|>")
    assert eot == tok.vocab_size - 1
    ids = tok.encode("Speak.<|endoftext|>All:")
    assert ids.count(eot) == 1
    assert tok.decode(ids) == "Speak.<|endoftext|>All:"
    assert eot not in tok.encode_ordinary("<|endoftext|>")


def test_save_and_load_give_identical_encoding(tmp_path):
    tok = BPETokenizer()
    tok.train(SAMPLE, vocab_size=330)
    tok.add_special("<|endoftext|>")
    tok.save(tmp_path / "tok.json")
    back = BPETokenizer.load(tmp_path / "tok.json")
    text = "First Citizen: speak, speak!<|endoftext|>"
    assert back.encode(text) == tok.encode(text)
    assert back.vocab_size == tok.vocab_size


def test_training_is_deterministic():
    a, b = BPETokenizer(), BPETokenizer()
    a.train(SAMPLE, vocab_size=320)
    b.train(SAMPLE, vocab_size=320)
    assert a.merges == b.merges


def test_doc_batches_streams_without_losing_or_splitting_docs(tmp_path):
    from ml.data.prepare import EOT, doc_batches

    docs = [f"Story number {i}. " + "word " * (i % 7) for i in range(53)]
    path = tmp_path / "corpus.txt"
    path.write_text(f"\n{EOT}\n".join(docs) + f"\n{EOT}\n")
    # tiny read pieces force stories to be cut at piece boundaries
    got = [d for batch in doc_batches(path, batch_docs=10, read_chars=37) for d in batch]
    assert got == [d.strip() for d in docs]
