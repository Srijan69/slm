"""
tests/test_tokenizer.py
-----------------------
Tests for the from-scratch **byte-level** BPE tokenizer.

The single most important property: EXACT round-trip correctness.
    decode(encode(text)) == text        (byte-exact, no whitespace fudging)

Because the tokenizer works on raw UTF-8 bytes with 256 base byte tokens,
this must hold for ARBITRARY input — unseen unicode, emoji, code, tabs —
not just words seen during training. A byte-level tokenizer therefore never
emits an <unk> token.

We pin the internal mechanics (_bytes_to_unicode, _get_word_freqs,
_get_stats, _merge) as well as the public train/encode/decode/save/load
surface, because a silent bug here corrupts every downstream token.
"""

import json
from pathlib import Path

import pytest

from tokenizer.bpe import BPETokenizer


# ── Byte↔unicode mapping (the GPT-2 trick) ────────────────────────

def test_bytes_to_unicode_covers_all_256_bytes():
    mapping = BPETokenizer._bytes_to_unicode()
    assert len(mapping) == 256
    assert set(mapping.keys()) == set(range(256))


def test_bytes_to_unicode_is_reversible():
    mapping = BPETokenizer._bytes_to_unicode()
    # every byte maps to a distinct, single printable char
    values = list(mapping.values())
    assert len(set(values)) == 256
    assert all(len(v) == 1 for v in values)


# ── Pre-tokenization + pair stats (the BPE mechanics) ─────────────

def test_get_word_freqs_counts_pretokens():
    tok = BPETokenizer(vocab_size=300)
    # each pre-token is a tuple of single-byte-unicode chars; repeats are counted
    freqs = tok._get_word_freqs(["the the"])
    # "the" appears twice, the leading-space variant " the" once (GPT-2 split
    # keeps the space with the following word)
    total = sum(freqs.values())
    assert total == 2
    assert all(isinstance(k, tuple) for k in freqs)


def test_get_stats_counts_adjacent_pairs():
    tok = BPETokenizer(vocab_size=300)
    stats = tok._get_stats({("l", "o", "w"): 2})
    assert stats[("l", "o")] == 2
    assert stats[("o", "w")] == 2


def test_get_stats_accumulates_across_words():
    tok = BPETokenizer(vocab_size=300)
    stats = tok._get_stats({("a", "b"): 1, ("x", "a", "b"): 2})
    # ("a","b") appears in both → 1 + 2 = 3
    assert stats[("a", "b")] == 3


def test_merge_combines_the_pair():
    tok = BPETokenizer(vocab_size=300)
    merged = tok._merge(("l", "l"), {("h", "e", "l", "l", "o"): 1})
    assert merged == {("h", "e", "ll", "o"): 1}


def test_merge_only_touches_the_target_pair():
    tok = BPETokenizer(vocab_size=300)
    merged = tok._merge(("e", "l"), {("h", "e", "l", "l", "o"): 1})
    # only the first e-l is adjacent; the trailing l stays separate
    assert merged == {("h", "el", "l", "o"): 1}


# ── Training tests ────────────────────────────────────────────────

def test_train_reserves_special_tokens_at_ids_0_to_2():
    tok = BPETokenizer(vocab_size=300)
    tok.train(["hello world"], verbose=False)
    assert tok.vocab["<pad>"] == 0
    assert tok.vocab["<bos>"] == 1
    assert tok.vocab["<eos>"] == 2


def test_train_includes_all_256_byte_tokens():
    tok = BPETokenizer(vocab_size=300)
    tok.train(["hello world"], verbose=False)
    # 3 specials + 256 base bytes must always be present, regardless of corpus
    byte_unicode = BPETokenizer._bytes_to_unicode()
    for b in range(256):
        assert byte_unicode[b] in tok.vocab


def test_train_sets_trained_flag():
    tok = BPETokenizer(vocab_size=300)
    assert tok._trained is False
    tok.train(["hello world"], verbose=False)
    assert tok._trained is True


def test_train_respects_vocab_size_ceiling():
    tok = BPETokenizer(vocab_size=280)
    tok.train(["the quick brown fox jumps over the lazy dog"] * 20, verbose=False)
    assert len(tok.vocab) <= 280


def test_train_builds_reverse_mapping():
    tok = BPETokenizer(vocab_size=300)
    tok.train(["hello world"], verbose=False)
    for token, idx in tok.vocab.items():
        assert tok._id_to_token[idx] == token


# ── Encode / decode tests ─────────────────────────────────────────

def _trained_tok(vocab_size=500):
    corpus = [
        "hello world",
        "hello there",
        "world is beautiful",
        "the quick brown fox jumps over the lazy dog",
    ] * 100
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(corpus, verbose=False)
    return tok


def test_encode_returns_list_of_ints():
    tok = _trained_tok()
    ids = tok.encode("hello world")
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert len(ids) > 0


def test_round_trip_preserves_seen_text():
    tok = _trained_tok()
    text = "hello world"
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_is_exact_no_strip_needed():
    tok = _trained_tok()
    # leading/trailing/internal whitespace must survive byte-exact
    text = "  hello   world \t"
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_unseen_unicode():
    tok = _trained_tok()
    # never appeared in training — byte-level still reconstructs it exactly
    text = "Ω≈ç√∫ 你好 🚀"
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_code_and_symbols():
    tok = _trained_tok()
    text = "def f(x):\n    return x ** 2  # π"
    assert tok.decode(tok.encode(text)) == text


def test_encode_never_emits_unk_for_unseen_input():
    # a byte-level tokenizer has no <unk>: every byte is representable
    tok = _trained_tok()
    assert "<unk>" not in tok.vocab


def test_encode_before_train_raises():
    tok = BPETokenizer(vocab_size=300)
    with pytest.raises(AssertionError):
        tok.encode("hello")


# ── Save / load tests ─────────────────────────────────────────────

def test_save_load_round_trip(tmp_path):
    tok = _trained_tok()
    path = tmp_path / "tok.json"
    tok.save(str(path))

    loaded = BPETokenizer.load(str(path))
    text = "hello world 🚀"
    # a reloaded tokenizer must encode identically and round-trip exactly
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_saved_file_is_valid_json(tmp_path):
    tok = _trained_tok()
    path = tmp_path / "tok.json"
    tok.save(str(path))
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert "vocab" in data
    assert "merges" in data
    assert data["vocab"]["<pad>"] == 0
