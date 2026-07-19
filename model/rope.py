"""
model/rope.py
-------------
Rotary Position Embedding (RoPE) — Su et al. 2021
https://arxiv.org/abs/2104.09864

WHY RoPE?
  Classic absolute PE (like original Transformer) is added to embeddings once.
  RoPE instead *rotates* Q and K vectors in the attention computation,
  encoding relative position directly into the dot-product similarity.
  This gives better length generalization and is used in LLaMA, Mistral, etc.

HOW IT WORKS (intuition):
  Each pair of dimensions (x₀, x₁) is treated as a 2D vector and rotated
  by angle (position × frequency). When you compute Q·K, the rotation
  difference encodes relative distance between tokens.
"""

import torch
import torch.nn as nn
from typing import Tuple


def precompute_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Precompute complex-valued rotation frequencies for all positions.

    Returns: Tensor of shape (max_seq_len, head_dim // 2) dtype=complex64
    Each entry is e^(i * position * freq) — a unit rotation in 2D.
    """
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"

    # Frequencies: θ_k = 1 / (theta ^ (2k / head_dim)), k = 0..head_dim/2
    # Shape: (head_dim // 2,)
    freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )

    # Position indices: 0, 1, 2, ..., max_seq_len - 1
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)

    # Outer product → shape: (max_seq_len, head_dim // 2)
    freqs = torch.outer(positions, freqs)

    # Convert to complex: e^(i * freq) = cos(freq) + i*sin(freq)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64

    return freqs_cis


def apply_rope(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE rotation to Q or K tensor.

    Args:
        x         : (batch, seq_len, n_heads, head_dim)  — Q or K
        freqs_cis : (seq_len, head_dim // 2)             — precomputed rotations

    Returns:
        Rotated tensor, same shape as x.
    """
    # Reshape x into pairs of dimensions: (batch, seq, heads, head_dim/2, 2)
    # Then view as complex: (batch, seq, heads, head_dim/2)
    x_complex = torch.view_as_complex(
        x.float().reshape(*x.shape[:-1], -1, 2)
    )

    # Broadcast freqs_cis: (1, seq_len, 1, head_dim // 2)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)

    # Complex multiply = rotation
    x_rotated = x_complex * freqs_cis

    # Back to real: (batch, seq, heads, head_dim)
    x_out = torch.view_as_real(x_rotated).flatten(-2)

    return x_out.type_as(x)


# ── Quick sanity test ─────────────────────────────────────────
if __name__ == "__main__":
    B, T, H, D = 2, 16, 4, 32  # batch, seq, heads, head_dim

    freqs = precompute_freqs_cis(head_dim=D, max_seq_len=T)
    q = torch.randn(B, T, H, D)
    q_rot = apply_rope(q, freqs)

    print(f"Input  shape : {q.shape}")
    print(f"Output shape : {q_rot.shape}")
    print(f"Rotation changes values: {not torch.allclose(q, q_rot)}")
    print("RoPE: OK ✓")
