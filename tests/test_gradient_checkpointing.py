"""
tests/test_gradient_checkpointing.py
------------------------------------
Gradient checkpointing must be a pure memory optimization:
same outputs, same gradients, config-driven, off by default.
"""

import textwrap

import pytest
import torch

from model.config import ModelConfig, SLMConfig
from model.transformer import SLM


def tiny_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=256,
        context_length=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def make_pair():
    """Two models with identical weights; one checkpointed, one not."""
    torch.manual_seed(0)
    base = SLM(tiny_cfg(use_gradient_checkpointing=False))
    ckpt = SLM(tiny_cfg(use_gradient_checkpointing=True))
    ckpt.load_state_dict(base.state_dict())
    return base, ckpt


class TestConfigWiring:
    def test_flag_defaults_to_false(self):
        assert ModelConfig().use_gradient_checkpointing is False

    def test_flag_can_be_enabled(self):
        cfg = tiny_cfg(use_gradient_checkpointing=True)
        assert cfg.use_gradient_checkpointing is True

    def test_flag_loads_from_yaml(self, tmp_path):
        yaml_text = textwrap.dedent("""\
            model:
              vocab_size: 256
              context_length: 64
              d_model: 64
              n_layers: 2
              n_heads: 4
              n_kv_heads: 2
              use_gradient_checkpointing: true
        """)
        path = tmp_path / "cfg.yaml"
        path.write_text(yaml_text)
        cfg = SLMConfig.from_yaml(str(path))
        assert cfg.model.use_gradient_checkpointing is True


class TestEquivalence:
    def test_forward_outputs_identical(self):
        base, ckpt = make_pair()
        base.train(), ckpt.train()
        tokens = torch.randint(0, 256, (2, 32))

        logits_base, _ = base(tokens)
        logits_ckpt, _ = ckpt(tokens)

        assert torch.allclose(logits_base, logits_ckpt, atol=1e-6)

    def test_gradients_identical(self):
        base, ckpt = make_pair()
        base.train(), ckpt.train()
        tokens = torch.randint(0, 256, (2, 32))
        targets = torch.randint(0, 256, (2, 32))

        for model in (base, ckpt):
            logits, _ = model(tokens)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()

        for (name, p_base), (_, p_ckpt) in zip(
            base.named_parameters(), ckpt.named_parameters()
        ):
            assert p_ckpt.grad is not None, f"no grad for {name}"
            assert torch.allclose(p_base.grad, p_ckpt.grad, atol=1e-6), \
                f"grad mismatch for {name}"

    def test_eval_mode_with_kv_cache_still_works(self):
        """Checkpointing must not interfere with the inference path."""
        base, ckpt = make_pair()
        base.eval(), ckpt.eval()
        tokens = torch.randint(0, 256, (1, 8))

        with torch.no_grad():
            logits_base, caches_base = base(tokens)
            logits_ckpt, caches_ckpt = ckpt(tokens)

        assert torch.allclose(logits_base, logits_ckpt, atol=1e-6)
        # KV caches must still be returned (checkpointing skipped in eval)
        assert caches_ckpt is not None and len(caches_ckpt) == 2
        for (k_b, v_b), (k_c, v_c) in zip(caches_base, caches_ckpt):
            assert torch.allclose(k_b, k_c, atol=1e-6)
            assert torch.allclose(v_b, v_c, atol=1e-6)
