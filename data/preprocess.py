"""
data/preprocess.py
------------------
Tokenize a text corpus into a flat token-ID stream serialized to disk as
raw uint16 (.bin). Loadable as a numpy memmap so training never has to
hold the whole corpus (or even the whole ID list) in RAM.

Layout: no header — just n_tokens * 2 bytes, little-endian uint16.
Each non-blank line is encoded and terminated with <eos>, so document
boundaries survive into the token stream.

Usage:
  python -m data.preprocess --tokenizer checkpoints/tokenizer_32k.json \
      --input data/processed/train.txt --output data/processed/train.bin
"""

import argparse

import numpy as np
from tqdm import tqdm

from tokenizer.bpe import BPETokenizer

_DTYPE = np.uint16
_FLUSH_EVERY = 1_000_000   # tokens buffered in RAM before each disk write


def tokenize_file(
    input_path: str,
    output_path: str,
    tokenizer: BPETokenizer,
    append_eos: bool = True,
    verbose: bool = False,
) -> int:
    """
    Stream `input_path` line by line, encode each non-blank line (+ <eos>),
    and append the IDs to `output_path` as raw uint16. Returns token count.
    """
    max_id = np.iinfo(_DTYPE).max
    if tokenizer.vocab_size > max_id + 1:
        raise ValueError(
            f"vocab_size {tokenizer.vocab_size} does not fit in uint16 "
            f"(max {max_id + 1} ids)"
        )

    n_tokens = 0
    buf: list[int] = []
    with open(input_path, encoding="utf-8") as fin, \
         open(output_path, "wb") as fout:
        lines = tqdm(fin, desc="tokenize", unit=" lines") if verbose else fin
        for line in lines:
            line = line.strip()
            if not line:
                continue
            ids = tokenizer.encode(line)
            if append_eos:
                ids.append(tokenizer.eos_id)
            buf.extend(ids)
            if len(buf) >= _FLUSH_EVERY:
                np.asarray(buf, dtype=_DTYPE).tofile(fout)
                n_tokens += len(buf)
                buf = []
        if buf:
            np.asarray(buf, dtype=_DTYPE).tofile(fout)
            n_tokens += len(buf)
    return n_tokens


def load_tokens(path: str) -> np.memmap:
    """Open a .bin written by tokenize_file as a read-only uint16 memmap."""
    return np.memmap(path, dtype=_DTYPE, mode="r")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True,
                        help="Path to a saved BPETokenizer JSON")
    parser.add_argument("--input", required=True, help="Input .txt corpus")
    parser.add_argument("--output", required=True, help="Output .bin path")
    args = parser.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    n = tokenize_file(args.input, args.output, tok, verbose=True)
    print(f"[Preprocess] {args.input} -> {args.output}: {n:,} tokens "
          f"({2 * n / 1e6:.1f} MB)")
