"""
tests/test_trainer_resume.py
----------------------------
Checkpoint save + resume for the Trainer.

Kaggle kills sessions after 12h, so a run must be able to stop and
continue exactly where it left off: model weights, optimizer state,
step counter, and best val loss all restored.
"""

import torch
import yaml
from torch.utils.data import DataLoader

from model.config import ModelConfig, TrainingConfig, SLMConfig
from model.transformer import SLM
from training.trainer import Trainer


# ── Helpers ──────────────────────────────────────────────────

def tiny_cfg(tmp_path, max_steps=2) -> SLMConfig:
    model = ModelConfig(
        vocab_size=256, context_length=64, d_model=64,
        n_layers=2, n_heads=4, n_kv_heads=2,
    )
    training = TrainingConfig(
        batch_size=2, gradient_accumulation=2, max_steps=max_steps,
        eval_interval=10_000, save_interval=10_000,   # never auto-fires in tests
        warmup_steps=2, learning_rate=1e-3, min_lr=1e-4,
    )
    return SLMConfig(
        model=model, training=training,
        experiment_name="test-resume", seed=0,
        checkpoint_dir=str(tmp_path),
    )


def make_loader(cfg: SLMConfig, n=8) -> DataLoader:
    g = torch.Generator().manual_seed(0)
    data = torch.randint(
        0, cfg.model.vocab_size, (n, cfg.model.context_length + 1), generator=g
    )
    return DataLoader(data, batch_size=cfg.training.batch_size)


def make_trainer(cfg: SLMConfig) -> Trainer:
    torch.manual_seed(cfg.seed)
    model = SLM(cfg.model)
    loader = make_loader(cfg)
    return Trainer(cfg, model, loader, loader)


# ── Config wiring ────────────────────────────────────────────

class TestCheckpointDirConfig:
    def test_slmconfig_has_checkpoint_dir(self, tmp_path):
        cfg = tiny_cfg(tmp_path)
        assert cfg.checkpoint_dir == str(tmp_path)

    def test_checkpoint_dir_loads_from_yaml(self, tmp_path):
        raw = {
            "model": {"vocab_size": 256, "context_length": 64, "d_model": 64,
                      "n_layers": 2, "n_heads": 4, "n_kv_heads": 2},
            "training": {"batch_size": 2, "max_steps": 2},
            "paths": {"checkpoint_dir": str(tmp_path / "ckpts")},
            "experiment": {"name": "yaml-test"},
        }
        yaml_path = tmp_path / "cfg.yaml"
        yaml_path.write_text(yaml.safe_dump(raw))

        cfg = SLMConfig.from_yaml(str(yaml_path))
        assert cfg.checkpoint_dir == str(tmp_path / "ckpts")

    def test_checkpoint_dir_defaults_when_absent(self, tmp_path):
        raw = {"model": {"vocab_size": 256, "context_length": 64, "d_model": 64,
                         "n_layers": 2, "n_heads": 4, "n_kv_heads": 2}}
        yaml_path = tmp_path / "cfg.yaml"
        yaml_path.write_text(yaml.safe_dump(raw))

        cfg = SLMConfig.from_yaml(str(yaml_path))
        assert cfg.checkpoint_dir == "./checkpoints"


# ── Save ─────────────────────────────────────────────────────

class TestSave:
    def test_save_checkpoint_writes_file(self, tmp_path):
        cfg = tiny_cfg(tmp_path)
        trainer = make_trainer(cfg)

        path = tmp_path / "ckpt.pt"
        trainer.save_checkpoint(str(path))

        assert path.exists()
        ckpt = torch.load(path, weights_only=True)
        for key in ("step", "model", "optimizer", "scaler", "best_val_loss"):
            assert key in ckpt, f"checkpoint missing key: {key}"

    def test_tag_save_respects_checkpoint_dir(self, tmp_path):
        cfg = tiny_cfg(tmp_path)
        trainer = make_trainer(cfg)

        trainer._save("step0")

        expected = tmp_path / "test-resume_step0.pt"
        assert expected.exists(), \
            f"_save must write into cfg.checkpoint_dir, not ./checkpoints: {expected}"


# ── Load / resume ────────────────────────────────────────────

class TestResume:
    def test_load_restores_full_training_state(self, tmp_path):
        cfg = tiny_cfg(tmp_path, max_steps=2)
        t1 = make_trainer(cfg)
        t1.train()                                  # runs 2 optimizer steps
        t1.best_val_loss = 3.21                     # pretend an eval happened
        path = tmp_path / "resume.pt"
        t1.save_checkpoint(str(path))

        t2 = make_trainer(cfg)                      # fresh weights, step 0
        t2.load_checkpoint(str(path))

        assert t2.step == 2
        assert t2.best_val_loss == 3.21

        # model weights identical
        for k, v in t1.model.state_dict().items():
            assert torch.equal(v, t2.model.state_dict()[k]), f"weight mismatch: {k}"

        # optimizer momentum/variance state identical
        s1 = t1.optimizer.state_dict()["state"]
        s2 = t2.optimizer.state_dict()["state"]
        assert set(s1.keys()) == set(s2.keys())
        for idx in s1:
            assert torch.equal(s1[idx]["exp_avg"], s2[idx]["exp_avg"])
            assert torch.equal(s1[idx]["exp_avg_sq"], s2[idx]["exp_avg_sq"])

    def test_resume_continues_to_max_steps(self, tmp_path):
        # First session: train to step 2, save
        cfg_a = tiny_cfg(tmp_path, max_steps=2)
        t1 = make_trainer(cfg_a)
        t1.train()
        path = tmp_path / "session1.pt"
        t1.save_checkpoint(str(path))

        # Second session: same run, higher max_steps → trains only the remainder
        cfg_b = tiny_cfg(tmp_path, max_steps=4)
        t2 = make_trainer(cfg_b)
        t2.load_checkpoint(str(path))
        assert t2.step == 2
        t2.train()
        assert t2.step == 4

    def test_loaded_model_matches_original_output(self, tmp_path):
        cfg = tiny_cfg(tmp_path, max_steps=2)
        t1 = make_trainer(cfg)
        t1.train()
        path = tmp_path / "eq.pt"
        t1.save_checkpoint(str(path))

        t2 = make_trainer(cfg)
        t2.load_checkpoint(str(path))

        x = torch.randint(0, cfg.model.vocab_size, (1, 16))
        t1.model.eval(); t2.model.eval()
        with torch.no_grad():
            logits1, _ = t1.model(x)
            logits2, _ = t2.model(x)
        assert torch.equal(logits1, logits2)
