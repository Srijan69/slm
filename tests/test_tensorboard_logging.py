"""
tests/test_tensorboard_logging.py
---------------------------------
Trainer must write TensorBoard scalars to cfg.log_dir so runs can be
inspected live with `tensorboard --logdir logs/`:

    train/loss            one point per optimizer step
    train/lr              the LR actually applied that step
    train/grad_norm       pre-clip global gradient norm
    train/tokens_per_sec  throughput per optimizer step
    val/loss              one point per eval

Pinned offline with the same micro model + tiny corpus as the pipeline test.
"""

from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from model.config import SLMConfig
from test_train_pipeline import _micro_config, _write_corpus

EXPECTED_TAGS = {
    "train/loss",
    "train/lr",
    "train/grad_norm",
    "train/tokens_per_sec",
    "val/loss",
}


def _scalars(log_dir: str) -> EventAccumulator:
    acc = EventAccumulator(log_dir)
    acc.Reload()
    return acc


def test_trainer_writes_tensorboard_scalars(tmp_path):
    from train import run

    cfg = SLMConfig.from_yaml(str(_micro_config(tmp_path)))
    _write_corpus(tmp_path / "processed")

    run(cfg)

    event_files = list(Path(cfg.log_dir).glob("events.out.tfevents.*"))
    assert event_files, "no TensorBoard event files written to cfg.log_dir"

    acc = _scalars(cfg.log_dir)
    tags = set(acc.Tags()["scalars"])
    assert EXPECTED_TAGS <= tags, f"missing scalar tags: {EXPECTED_TAGS - tags}"

    # micro config trains max_steps=2 with eval_interval=1:
    # train scalars at steps 1 and 2, val at steps 1 and 2.
    assert [s.step for s in acc.Scalars("train/loss")] == [1, 2]
    assert [s.step for s in acc.Scalars("val/loss")] == [1, 2]

    # Sanity on values: loss near ln(vocab) at init, throughput positive.
    assert 0.0 < acc.Scalars("train/loss")[0].value < 20.0
    assert acc.Scalars("train/tokens_per_sec")[0].value > 0.0
    assert acc.Scalars("train/grad_norm")[0].value > 0.0
    assert acc.Scalars("train/lr")[0].value > 0.0
