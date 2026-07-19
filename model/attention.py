"""
model/attention.py
------------------
Grouped Query Attention (GQA) with RoPE and KV-Cache.

WHY GQA?
  Standard Multi-Head Attention (MHA): every head has its own K, V.
  Multi-Query Attention (MQA): all heads share ONE K, V (saves memory, loses quality).
  GQA is the sweet spot: small groups of heads share K, V.
  Used in LLaMA-2 70B, Mistral 7B, Gemma, etc.

  Example (this config): n_heads=8, n_kv_heads=2 → 4 query heads share 1 K,V pair.

KV-CACHE for inference:
  During generation, we append one token at a time. Without caching,
  we'd re-compute K,V for ALL past tokens every step — O(n²) wasted work.
  With KV-cache we store past K,V and only compute for the NEW token. O(1) per step.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from model.config import ModelConfig
from model.rope import apply_rope


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads    = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_groups   = cfg.n_groups      # = n_heads // n_kv_heads
        self.head_dim   = cfg.head_dim
        self.d_model    = cfg.d_model

        # Projections
        # Q: full n_heads worth of heads
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads    * cfg.head_dim, bias=False)
        # K, V: only n_kv_heads (smaller!)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        # Output
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.dropout = nn.Dropout(cfg.dropout)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

    def forward(
        self,
        x: torch.Tensor,                        # (B, T, d_model)
        freqs_cis: torch.Tensor,                # (T, head_dim//2)  precomputed RoPE
        mask: Optional[torch.Tensor] = None,    # (T, T) causal mask
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        B, T, _ = x.shape

        # ── Linear projections ─────────────────────────────────
        q = self.wq(x)  # (B, T, n_heads * head_dim)
        k = self.wk(x)  # (B, T, n_kv_heads * head_dim)
        v = self.wv(x)  # (B, T, n_kv_heads * head_dim)

        # Reshape to (B, T, n_heads, head_dim)
        q = q.view(B, T, self.n_heads,    self.head_dim)
        k = k.view(B, T, self.n_kv_heads, self.head_dim)
        v = v.view(B, T, self.n_kv_heads, self.head_dim)

        # ── Apply RoPE to Q and K ──────────────────────────────
        q = apply_rope(q, freqs_cis)
        k = apply_rope(k, freqs_cis)

        # ── KV Cache (inference only) ──────────────────────────
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=1)  # append new K
            v = torch.cat([v_cache, v], dim=1)
        new_kv_cache = (k, v)

        # ── Expand K, V for GQA ────────────────────────────────
        # Repeat K, V so each group of query heads has a matching K, V
        # (B, T_kv, n_kv_heads, head_dim) → (B, T_kv, n_heads, head_dim)
        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=2)
            v = v.repeat_interleave(self.n_groups, dim=2)

        # ── Attention ──────────────────────────────────────────
        # Move heads dimension before seq: (B, n_heads, T, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product: (B, n_heads, T_q, T_kv)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask (upper triangle = -inf → softmax → 0)
        if mask is not None:
            T_kv = k.shape[2]
            attn = attn + mask[:T, :T_kv]

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum of V: (B, n_heads, T, head_dim)
        out = torch.matmul(attn, v)

        # ── Reshape & output projection ────────────────────────
        out = out.transpose(1, 2).contiguous()   # (B, T, n_heads, head_dim)
        out = out.view(B, T, -1)                 # (B, T, d_model)
        out = self.wo(out)

        return out, new_kv_cache


def build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Upper-triangular mask that prevents attention to future tokens.
    Returns (seq_len, seq_len) with 0 on/below diagonal, -inf above.
    """
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    mask = torch.triu(mask, diagonal=1)   # keep diagonal (self-attention is OK)
    return mask


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    from model.config import ModelConfig
    from model.rope import precompute_freqs_cis

    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg)

    B, T = 2, 16
    x = torch.randn(B, T, cfg.d_model)
    freqs = precompute_freqs_cis(cfg.head_dim, T)
    mask = build_causal_mask(T, x.device)

    out, kv = attn(x, freqs, mask)
    print(f"Input : {x.shape}")
    print(f"Output: {out.shape}")
    print("GQA: OK ✓")
