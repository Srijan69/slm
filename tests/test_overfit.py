"""
tests/test_overfit.py
---------------------
The classic learnability sanity check: an overparameterized model must be
able to memorize ONE fixed batch, driving loss from ~ln(vocab) to ~0.
If it can't, gradients are broken somewhere (RoPE, GQA, SwiGLU, norm, ...)
even though every forward-shape test passes.
"""

import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.transformer import SLM


def test_overfits_single_batch_to_near_zero_loss():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=300,       # byte-level BPE floor (256 bytes + specials)
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
    model = SLM(cfg)
    model.train()

    # One fixed random batch — pure memorization target.
    tokens = torch.randint(0, cfg.vocab_size, (4, cfg.context_length + 1))
    x, y = tokens[:, :-1], tokens[:, 1:]

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    first_loss = None
    for _ in range(400):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        if first_loss is None:
            first_loss = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Started near ln(300) ≈ 5.7 (uniform guessing) ...
    assert first_loss > 4.0, f"initial loss {first_loss:.3f} suspiciously low"
    # ... and memorized the batch.
    assert loss.item() < 0.1, f"loss stuck at {loss.item():.3f} — gradients broken?"
