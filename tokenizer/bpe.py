"""
tokenizer/bpe.py
----------------
Byte-level Byte-Pair Encoding (BPE) — from scratch, GPT-2 / tiktoken style.

WHY BYTE-LEVEL?
  Operating on raw UTF-8 bytes makes the 256 byte values the base vocabulary,
  so ANY input — unseen unicode, emoji, code, tabs — is always representable.
  There is no <unk> token and no out-of-vocabulary text.

ALGORITHM (training):
  1. Pre-tokenize with the GPT-2 regex (keeps a leading space on words; never
     merges across word / number / punctuation boundaries).
  2. Encode each pre-token's UTF-8 bytes as "byte-unicode" chars — a reversible
     byte<->printable-char map so the saved vocab stays JSON-safe.
  3. Count adjacent symbol pairs, merge the most frequent, repeat until
     vocab_size is reached. Each merge is an ordered rule.

ALGORITHM (encoding):
  Pre-tokenize, map to byte-unicode chars, then apply learned merges in rank
  order (lowest merge index first) until none apply.

ALGORITHM (decoding):
  Concatenate token strings, map every byte-unicode char back to its raw byte,
  then UTF-8 decode. Multi-byte characters reassemble correctly even when their
  bytes span token boundaries.
"""

import json
import collections
from pathlib import Path
from typing import Dict, List, Tuple

import regex


class BPETokenizer:

    # <unk> intentionally omitted: byte-level BPE can encode every input.
    SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]

    # GPT-2 pre-tokenization pattern (needs the `regex` module for \p{...}).
    PATTERN = (
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+"""
        r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}           # token_string -> id
        self.merges: List[Tuple[str, str]] = []   # ordered merge rules
        self._id_to_token: Dict[int, str] = {}    # id -> token_string
        self._merge_ranks: Dict[Tuple[str, str], int] = {}
        self._pattern = regex.compile(self.PATTERN)
        self._byte_encoder = self._bytes_to_unicode()          # {byte: char}
        self._byte_decoder = {c: b for b, c in self._byte_encoder.items()}
        self._trained = False

    # ── Byte↔unicode mapping (GPT-2 trick) ────────────────────────
    @staticmethod
    def _bytes_to_unicode() -> Dict[int, str]:
        """Reversible map from each of the 256 byte values to a distinct
        printable unicode char, so vocab keys stay JSON-safe. Bytes that are
        already printable map to themselves; the rest are shifted into an
        unused unicode range."""
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return {b: chr(c) for b, c in zip(bs, cs)}

    # ── BPE mechanics ──────────────────────────────────────────────
    def _get_word_freqs(self, corpus: List[str]) -> Dict[Tuple[str, ...], int]:
        """Pre-tokenize the corpus and count each pre-token. Every pre-token
        becomes a tuple of single byte-unicode chars (its UTF-8 bytes mapped
        through _byte_encoder)."""
        freqs: "collections.Counter[Tuple[str, ...]]" = collections.Counter()
        for text in corpus:
            for pretoken in self._pattern.findall(text):
                symbols = tuple(
                    self._byte_encoder[b] for b in pretoken.encode("utf-8")
                )
                freqs[symbols] += 1
        return dict(freqs)

    def _get_stats(
        self, word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, str], int]:
        """Count every adjacent symbol pair, weighted by word frequency."""
        stats: "collections.Counter[Tuple[str, str]]" = collections.Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                stats[(word[i], word[i + 1])] += freq
        return dict(stats)

    def _merge(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[Tuple[str, ...], int],
    ) -> Dict[Tuple[str, ...], int]:
        """Combine every adjacent occurrence of `pair` into one symbol."""
        merged = pair[0] + pair[1]
        new_freqs: Dict[Tuple[str, ...], int] = {}
        for word, freq in word_freqs.items():
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and word[i] == pair[0]
                    and word[i + 1] == pair[1]
                ):
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_freqs[tuple(new_word)] = freq
        return new_freqs

    # ── Training ───────────────────────────────────────────────────
    def train(self, corpus: List[str], verbose: bool = True) -> None:
        # 1. special tokens occupy ids 0..len(SPECIAL_TOKENS)-1
        self.vocab = {}
        for special in self.SPECIAL_TOKENS:
            self.vocab[special] = len(self.vocab)

        # 2. all 256 base byte tokens — guarantees any input is representable
        for b in range(256):
            ch = self._byte_encoder[b]
            if ch not in self.vocab:
                self.vocab[ch] = len(self.vocab)

        # 3. learn merges over byte-pair stats until the ceiling is hit
        self.merges = []
        word_freqs = self._get_word_freqs(corpus)
        while len(self.vocab) < self.vocab_size:
            stats = self._get_stats(word_freqs)
            if not stats:
                break
            best = max(stats, key=stats.get)
            word_freqs = self._merge(best, word_freqs)
            merged = best[0] + best[1]
            self.merges.append(best)
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)
            if verbose:
                print(f"merge {len(self.merges)}: {best} -> {merged!r}")

        self._id_to_token = {i: t for t, i in self.vocab.items()}
        self._merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._trained = True

    # ── Encoding / decoding ────────────────────────────────────────
    def _apply_merges(self, word: List[str]) -> List[str]:
        """Repeatedly merge the lowest-rank learned pair present in `word`."""
        while len(word) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and word[i] == best_pair[0]
                    and word[i + 1] == best_pair[1]
                ):
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text: str) -> List[int]:
        assert self._trained, "Tokenizer must be trained (or loaded) before encoding."
        ids: List[int] = []
        for pretoken in self._pattern.findall(text):
            word = [self._byte_encoder[b] for b in pretoken.encode("utf-8")]
            for symbol in self._apply_merges(word):
                ids.append(self.vocab[symbol])
        return ids

    def decode(self, ids: List[int]) -> str:
        """Byte-exact inverse of encode. Special tokens are dropped; all other
        tokens are mapped back to raw bytes and UTF-8 decoded as one buffer, so
        multi-byte chars split across tokens reassemble correctly."""
        special_ids = {
            self.vocab[t] for t in self.SPECIAL_TOKENS if t in self.vocab
        }
        buf = bytearray()
        for i in ids:
            if i in special_ids:
                continue
            for ch in self._id_to_token[i]:
                buf.append(self._byte_decoder[ch])
        return buf.decode("utf-8")

    # ── Persistence ────────────────────────────────────────────────
    def save(self, path: str) -> None:
        data = {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(vocab_size=data["vocab_size"])
        tok.vocab = {t: int(i) for t, i in data["vocab"].items()}
        tok.merges = [tuple(pair) for pair in data["merges"]]
        tok._id_to_token = {i: t for t, i in tok.vocab.items()}
        tok._merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok._trained = True
        return tok

    # ── Convenience accessors for special-token ids ────────────────
    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.vocab["<eos>"]
