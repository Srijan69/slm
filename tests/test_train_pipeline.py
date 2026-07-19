"""
tests/test_train_pipeline.py
----------------------------
train.py orchestrates: config → (download) → tokenizer → preprocess →
dataloaders → Trainer.train(). Pinned here offline with a micro model and
a tiny local corpus (download is skipped when the .txt files already exist).
"""

from pathlib import Path

import pytest
import yaml

from model.config import SLMConfig


def _micro_config(tmp_path: Path) -> Path:
    """Write a self-contained micro config with every path inside tmp_path."""
    cfg = {
        "model": {
            "vocab_size": 300,
            "context_length": 16,
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
        },
        "data": {
            "dataset": "wikitext-tiny",
            "cache_dir": str(tmp_path / "cache"),
            "processed_dir": str(tmp_path / "processed"),
            "tokenizer_train_lines": 100,
        },
        "training": {
            "batch_size": 2,
            "gradient_accumulation": 1,
            "max_steps": 2,
            "eval_interval": 1,
            "save_interval": 1,
            "warmup_steps": 1,
        },
        "paths": {
            "tokenizer_path": str(tmp_path / "ckpt" / "tokenizer.json"),
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "log_dir": str(tmp_path / "logs"),
        },
        "experiment": {"name": "micro-test", "seed": 42},
    }
    path = tmp_path / "micro.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _write_corpus(processed_dir: Path):
    """Tiny train/val text files, enough tokens for a couple of batches."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "the quick brown fox jumps over the lazy dog",
        "pack my box with five dozen liquor jugs",
        "sphinx of black quartz judge my vow",
        "how vexingly quick daft zebras jump",
    ] * 8
    (processed_dir / "train.txt").write_text("\n".join(lines), encoding="utf-8")
    (processed_dir / "validation.txt").write_text(
        "\n".join(lines[:8]), encoding="utf-8"
    )


def test_config_parses_data_and_paths(tmp_path):
    """data: and paths: sections must survive YAML → SLMConfig."""
    cfg = SLMConfig.from_yaml(str(_micro_config(tmp_path)))
    assert cfg.data.dataset == "wikitext-tiny"
    assert cfg.data.processed_dir == str(tmp_path / "processed")
    assert cfg.data.tokenizer_train_lines == 100
    assert cfg.tokenizer_path == str(tmp_path / "ckpt" / "tokenizer.json")
    assert cfg.log_dir == str(tmp_path / "logs")


def test_pipeline_end_to_end_offline(tmp_path):
    """Full run on a micro model: tokenizer + bins + checkpoints all created."""
    from train import run

    cfg_path = _micro_config(tmp_path)
    cfg = SLMConfig.from_yaml(str(cfg_path))
    _write_corpus(tmp_path / "processed")

    trainer = run(cfg)

    # tokenizer trained + saved
    assert Path(cfg.tokenizer_path).exists()
    # corpus tokenized + serialized
    assert (tmp_path / "processed" / "train.bin").exists()
    assert (tmp_path / "processed" / "validation.bin").exists()
    # training actually ran to max_steps and checkpointed
    assert trainer.step == 2
    assert list(Path(cfg.checkpoint_dir).glob("micro-test_*.pt"))


def test_pipeline_is_idempotent_and_resumable(tmp_path):
    """Second run reuses tokenizer/bins and resumes from a checkpoint."""
    from train import run

    cfg = SLMConfig.from_yaml(str(_micro_config(tmp_path)))
    _write_corpus(tmp_path / "processed")

    run(cfg)
    tok_mtime = Path(cfg.tokenizer_path).stat().st_mtime
    bin_mtime = (tmp_path / "processed" / "train.bin").stat().st_mtime

    ckpt = Path(cfg.checkpoint_dir) / "micro-test_step2.pt"
    assert ckpt.exists()

    cfg2 = SLMConfig.from_yaml(str(_micro_config(tmp_path)))
    cfg2.training.max_steps = 3
    trainer = run(cfg2, resume=str(ckpt))

    # artifacts were reused, not rebuilt
    assert Path(cfg.tokenizer_path).stat().st_mtime == tok_mtime
    assert (tmp_path / "processed" / "train.bin").stat().st_mtime == bin_mtime
    # resumed at step 2, trained on to step 3
    assert trainer.step == 3
