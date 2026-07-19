"""
model/transformer.py
--------------------
Decoder-only Transformer — wires every component together.

Architecture (one block):
    x → RMSNorm → GroupedQueryAttention → residual add
      → RMSNorm → SwiGLU FFN            → residual add

Full model:
    tokens → Embedding → [N × TransformerBlock] → RMSNorm → Linear (vocab logits)

This is the same high-level design as LLaMA / Mistral / Gemma.
Pre-norm (norm before attention) is more stable than original post-norm.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple

from model.config import ModelConfig
from model.attention import GroupedQueryAttention, build_causal_mask
from model.feedforward import RMSNorm, SwiGLU
from model.rope import precompute_freqs_cis


class TransformerBlock(nn.Module):
    """One decoder block: Attention + FFN, both with pre-norm + residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn  = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn   = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
        kv_cache: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:

        # ── Attention sub-layer ────────────────────────────────
        h, new_kv = self.attn(self.norm1(x), freqs_cis, mask, kv_cache)
        x = x + h                    # residual connection

        # ── FFN sub-layer ──────────────────────────────────────
        x = x + self.ffn(self.norm2(x))

        return x, new_kv


class SLM(nn.Module):
    """
    Small Language Model — decoder-only Transformer.

    Input  : token IDs  (B, T)    int64
    Output : logits     (B, T, V) float32
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # ── Token Embedding ────────────────────────────────────
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # ── Transformer Blocks ─────────────────────────────────
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.n_layers)
        ])

        # ── Final Norm + LM Head ───────────────────────────────
        self.norm_final = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: embed and lm_head share weights (saves ~vocab_size * d_model params)
        # Same trick used in GPT-2, LLaMA, etc.
        self.lm_head.weight = self.embed.weight

        # ── Precompute RoPE frequencies ─────────────────────────
        freqs = precompute_freqs_cis(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.context_length,
            theta=cfg.rope_theta,
        )
        self.register_buffer("freqs_cis", freqs)

        # ── Initialize weights ─────────────────────────────────
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Small std for stability (GPT-2 style init)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,                         # (B, T)
        kv_caches: Optional[List[Tuple]] = None,      # per-layer KV cache (inference)
    ) -> Tuple[torch.Tensor, Optional[List[Tuple]]]:

        B, T = tokens.shape
        assert T <= self.cfg.context_length, \
            f"Sequence length {T} exceeds context_length {self.cfg.context_length}"

        # ── Token + positional info ────────────────────────────
        x = self.embed(tokens)                         # (B, T, d_model)

        # Slice the precomputed RoPE freqs for this sequence length
        freqs = self.freqs_cis[:T]

        # Causal mask: prevent attending to future tokens
        mask = build_causal_mask(T, tokens.device)

        # ── Forward through blocks ─────────────────────────────
        # Gradient checkpointing: only during training with grad enabled,
        # never on the inference/KV-cache path.
        use_ckpt = (
            self.cfg.use_gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )

        new_kv_caches = []
        for i, block in enumerate(self.blocks):
            kv = kv_caches[i] if kv_caches is not None else None
            if use_ckpt:
                x, new_kv = torch.utils.checkpoint.checkpoint(
                    block, x, freqs, mask, kv, use_reentrant=False
                )
            else:
                x, new_kv = block(x, freqs, mask, kv)
            new_kv_caches.append(new_kv)

        # ── Output projection ──────────────────────────────────
        x = self.norm_final(x)
        logits = self.lm_head(x)                       # (B, T, vocab_size)

        return logits, new_kv_caches

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    from model.config import ModelConfig

    cfg = ModelConfig()
    model = SLM(cfg)

    B, T = 2, 32
    tokens = torch.randint(0, cfg.vocab_size, (B, T))

    logits, _ = model(tokens)

    print(f"Input  shape : {tokens.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Parameters   : {model.count_parameters():,}")
    print("SLM forward: OK ✓")
