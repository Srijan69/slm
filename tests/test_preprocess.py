"""
tests/test_preprocess.py
------------------------
data/preprocess.py turns a text corpus into a flat uint16 token stream on
disk (.bin, memmap-loadable). A silent bug here corrupts all training, so
the round-trip (text -> .bin -> ids) is pinned exactly.
"""

import numpy as np
import pytest
import torch

from data.preprocess import tokenize_file, load_tokens
from tokenizer.bpe import BPETokenizer
from training.dataset import BinTokenDataset


CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "sphinx of black quartz judge my vow",
]


@pytest.fixture(scope="module")
def tokenizer():
    tok = BPETokenizer(vocab_size=280)   # 256 bytes + specials + a few merges
    tok.train(CORPUS, verbose=False)
    return tok


@pytest.fixture()
def text_file(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(
        "the quick brown fox\n"
        "\n"                       # blank line — must be skipped
        "pack my box\n",
        encoding="utf-8",
    )
    return path


def test_roundtrip_matches_direct_encode(tokenizer, text_file, tmp_path):
    """Tokens on disk == encode(line) + [eos] per non-blank line, in order."""
    out = tmp_path / "corpus.bin"
    tokenize_file(str(text_file), str(out), tokenizer)

    expected = (
        tokenizer.encode("the quick brown fox") + [tokenizer.eos_id]
        + tokenizer.encode("pack my box") + [tokenizer.eos_id]
    )
    ids = load_tokens(str(out))
    assert ids.tolist() == expected


def test_output_is_uint16_and_sized_exactly(tokenizer, text_file, tmp_path):
    """.bin is a raw uint16 stream: file size must be exactly 2 bytes/token."""
    out = tmp_path / "corpus.bin"
    n_tokens = tokenize_file(str(text_file), str(out), tokenizer)

    ids = load_tokens(str(out))
    assert ids.dtype == np.uint16
    assert len(ids) == n_tokens
    assert out.stat().st_size == 2 * n_tokens


def test_vocab_too_large_for_uint16_rejected(tmp_path, text_file):
    """vocab > 65535 can't be stored as uint16 — must fail loudly, not wrap."""
    tok = BPETokenizer(vocab_size=100_000)
    with pytest.raises(ValueError, match="uint16"):
        tokenize_file(str(text_file), str(tmp_path / "x.bin"), tok)


def test_bin_token_dataset_windows(tokenizer, text_file, tmp_path):
    """BinTokenDataset yields (context_len+1,) long tensors matching the stream."""
    out = tmp_path / "corpus.bin"
    n_tokens = tokenize_file(str(text_file), str(out), tokenizer)

    context_len = 4
    ds = BinTokenDataset(str(out), context_len)

    assert len(ds) == (n_tokens - 1) // context_len   # same rule as TokenDataset

    ids = load_tokens(str(out))
    sample = ds[0]
    assert isinstance(sample, torch.Tensor)
    assert sample.dtype == torch.long
    assert sample.shape == (context_len + 1,)
    assert sample.tolist() == ids[: context_len + 1].tolist()

    last = ds[len(ds) - 1]
    start = (len(ds) - 1) * context_len
    assert last.tolist() == ids[start : start + context_len + 1].tolist()
