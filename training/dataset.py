"""
training/dataset.py
-------------------
PyTorch Dataset that turns a token list into (context_length+1) windows
for next-token prediction training.

Each sample is a sequence of (context_length + 1) tokens.
  - Input  = sample[:-1]  (first context_length tokens)
  - Target = sample[1:]   (shifted by one — predict next token)
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List


class TokenDataset(Dataset):
    """
    Sliding-window dataset over a flat list of token IDs.

    Args:
        token_ids    : flat list of all token IDs from the corpus
        context_len  : number of tokens in each input window
    """

    def __init__(self, token_ids: List[int], context_len: int):
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.context_len = context_len
        # Each sample needs context_len + 1 tokens (input + one target)
        self.n_samples = (len(self.tokens) - 1) // context_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.context_len
        end   = start + self.context_len + 1   # +1 for the target
        return self.tokens[start:end]           # shape: (context_len + 1,)


class BinTokenDataset(Dataset):
    """
    Sliding-window dataset over a uint16 .bin token file written by
    data/preprocess.py. The file is memory-mapped, so only the windows
    actually requested are ever copied into RAM (context_len+1 tokens
    per __getitem__) — the corpus itself never loads fully.

    Windowing rule is identical to TokenDataset.
    """

    def __init__(self, bin_path: str, context_len: int):
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.context_len = context_len
        self.n_samples = (len(self.tokens) - 1) // context_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.context_len
        end   = start + self.context_len + 1   # +1 for the target
        # Copy just this window out of the memmap; torch has no uint16,
        # so widen to int64 (the dtype cross_entropy expects anyway).
        window = np.asarray(self.tokens[start:end], dtype=np.int64)
        return torch.from_numpy(window)         # shape: (context_len + 1,)


def build_dataloaders(
    train_ids: List[int],
    val_ids: List[int],
    context_len: int,
    batch_size: int,
    num_workers: int = 0,
):
    """Convenience function to build train + val DataLoaders."""
    from torch.utils.data import DataLoader

    train_ds = TokenDataset(train_ids, context_len)
    val_ds   = TokenDataset(val_ids,   context_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    print(f"[Dataset] Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples")
    return train_loader, val_loader
