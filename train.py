"""
train.py
--------
End-to-end training entry point. Orchestrates the full pipeline:

  config → (download) → tokenizer → preprocess (.bin) → dataloaders → Trainer

Every stage is idempotent: existing artifacts (txt corpus, tokenizer JSON,
.bin token files) are reused, so re-running is cheap and interrupted runs
(e.g. Kaggle's 12h session cap) can resume with --resume.

Usage:
  python train.py --config configs/base.yaml
  python train.py --config configs/medium.yaml --resume checkpoints/slm-medium-v1_step500.pt
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader

from data.preprocess import tokenize_file
from model.config import SLMConfig
from model.transformer import SLM
from tokenizer.bpe import BPETokenizer
from training.dataset import BinTokenDataset
from training.trainer import Trainer


def ensure_text_data(cfg: SLMConfig) -> Tuple[Path, Path]:
    """Return (train.txt, validation.txt), downloading the corpus if absent."""
    processed = Path(cfg.data.processed_dir)
    train_txt = processed / f"{cfg.data.train_split}.txt"
    val_txt = processed / f"{cfg.data.val_split}.txt"

    if train_txt.exists() and val_txt.exists():
        print(f"[Data] Reusing corpus in {processed}")
        return train_txt, val_txt

    from data.download import download_and_save  # deferred: pulls in `datasets`
    download_and_save(
        dataset_key=cfg.data.dataset,
        cache_dir=cfg.data.cache_dir,
        output_dir=str(processed),
    )
    return train_txt, val_txt


def ensure_tokenizer(cfg: SLMConfig, train_txt: Path) -> BPETokenizer:
    """Load the saved tokenizer, or train one on the corpus and save it."""
    tok_path = Path(cfg.tokenizer_path)
    if tok_path.exists():
        print(f"[Tokenizer] Loading {tok_path}")
        return BPETokenizer.load(str(tok_path))

    # Cap the training corpus: BPE merge training is O(unique words × merges)
    limit = cfg.data.tokenizer_train_lines
    lines = []
    with open(train_txt, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lines.append(line)
            if limit is not None and len(lines) >= limit:
                break

    print(f"[Tokenizer] Training vocab={cfg.model.vocab_size} on {len(lines):,} lines")
    tok = BPETokenizer(vocab_size=cfg.model.vocab_size)
    tok.train(lines, verbose=False)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))
    return tok


def ensure_bins(
    cfg: SLMConfig, tok: BPETokenizer, train_txt: Path, val_txt: Path
) -> Tuple[Path, Path]:
    """Tokenize each split to a uint16 .bin next to its .txt (skip if present)."""
    bins = []
    for txt in (train_txt, val_txt):
        bin_path = txt.with_suffix(".bin")
        if bin_path.exists():
            print(f"[Preprocess] Reusing {bin_path}")
        else:
            n = tokenize_file(str(txt), str(bin_path), tok)
            print(f"[Preprocess] {txt.name} -> {bin_path.name}: {n:,} tokens")
        bins.append(bin_path)
    return bins[0], bins[1]


def run(cfg: SLMConfig, resume: Optional[str] = None) -> Trainer:
    """Execute the full pipeline and return the (trained) Trainer."""
    torch.manual_seed(cfg.seed)

    train_txt, val_txt = ensure_text_data(cfg)
    tok = ensure_tokenizer(cfg, train_txt)
    train_bin, val_bin = ensure_bins(cfg, tok, train_txt, val_txt)

    train_ds = BinTokenDataset(str(train_bin), cfg.model.context_length)
    val_ds = BinTokenDataset(str(val_bin), cfg.model.context_length)
    print(f"[Dataset] Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = SLM(cfg.model)
    trainer = Trainer(cfg, model, train_loader, val_loader)
    if resume is not None:
        trainer.load_checkpoint(resume)
    trainer.train()
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Train the SLM end to end")
    parser.add_argument("--config", default="configs/base.yaml",
                        help="Path to a YAML config")
    parser.add_argument("--resume", default=None,
                        help="Checkpoint .pt to resume from")
    args = parser.parse_args()

    cfg = SLMConfig.from_yaml(args.config)
    run(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
