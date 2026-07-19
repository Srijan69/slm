"""
model/feedforward.py
--------------------
Feed-Forward Network with SwiGLU activation + RMSNorm.

WHY SwiGLU?
  Standard FFN: Linear → ReLU → Linear
  SwiGLU:       (Linear_gate ⊙ SiLU(Linear_up)) → Linear_down
  The gate controls how much of each feature flows through.
  Used in PaLM, LLaMA, Mistral, Gemma — consistently outperforms ReLU/GELU FFNs.

WHY RMSNorm instead of LayerNorm?
  LayerNorm subtracts mean AND divides by std → 2 ops.
  RMSNorm only divides by RMS (root mean square) → 1 op, ~10% faster.
  LLaMA, Mistral, Gemma all use RMSNorm. Quality is equivalent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    y = x / RMS(x) * weight    (no mean subtraction, no bias)
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # learned scale (gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS along last dimension
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Architecture:
        gate  = Linear(x)           — "how much to let through"
        up    = Linear(x)           — "what to let through"
        inner = SiLU(gate) ⊙ up    — gated activation
        out   = Linear(inner)       — project back to d_model

    Note: 3 weight matrices (gate, up, down) vs. standard FFN's 2.
    To keep total params similar, hidden_dim is set to ~2/3 * 4*d_model ≈ 2.67*d_model.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = cfg.ffn_hidden

        self.w_gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_up   = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(gate) ⊙ up — elementwise product
        gate = F.silu(self.w_gate(x))
        up   = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    from model.config import ModelConfig

    cfg = ModelConfig()

    norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    ffn  = SwiGLU(cfg)

    x = torch.randn(2, 16, cfg.d_model)

    normed = norm(x)
    out    = ffn(normed)

    print(f"RMSNorm input  mean: {x.mean().item():.4f}  std: {x.std().item():.4f}")
    print(f"RMSNorm output mean: {normed.mean().item():.4f}  std: {normed.std().item():.4f}")
    print(f"SwiGLU output shape: {out.shape}")
    print("FFN + RMSNorm: OK ✓")
