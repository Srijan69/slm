"""
tests/test_kaggle_kernel.py
---------------------------
The Kaggle kernel wrapper is the only code that runs unattended on a GPU
budget (30h/week) — a broken metadata file or a `pip install -r
requirements.txt` (which would clobber Kaggle's preinstalled CUDA torch)
wastes a whole session. Pin the invariants locally.
"""

import importlib.util
import json
from pathlib import Path

KAGGLE_DIR = Path(__file__).resolve().parents[1] / "kaggle"


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location(
        "slm_pretrain", KAGGLE_DIR / "slm_pretrain.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kernel_metadata_is_push_valid():
    """kernel-metadata.json must have the fields `kaggle kernels push` needs,
    and point at a code file that actually exists."""
    meta = json.loads((KAGGLE_DIR / "kernel-metadata.json").read_text())

    user, slug = meta["id"].split("/")
    assert user, "id must be <kaggle-username>/<slug>"
    assert slug == "slm-pretrain"

    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True  # needed for git clone + HF download
    assert (KAGGLE_DIR / meta["code_file"]).exists()


def test_kernel_script_compiles_and_never_blind_installs_requirements():
    """The script must be valid Python, and must never `pip install -r
    requirements.txt` — the torch>=2.2.0 pin would replace Kaggle's
    CUDA build with a CPU wheel."""
    src = (KAGGLE_DIR / "slm_pretrain.py").read_text(encoding="utf-8")
    compile(src, "slm_pretrain.py", "exec")
    assert "requirements.txt" not in src


def test_latest_checkpoint_picks_highest_step(tmp_path):
    """Resume must use the highest step number, not file mtime — mtimes are
    meaningless on restored /kaggle/input copies."""
    mod = _load_kernel_module()

    assert mod.latest_checkpoint(tmp_path) is None  # empty dir → fresh start

    for step in (500, 2000, 1000):
        (tmp_path / f"slm-medium-v1_step{step}.pt").write_bytes(b"x")
    (tmp_path / "not_a_checkpoint.pt").write_bytes(b"x")

    picked = mod.latest_checkpoint(tmp_path)
    assert picked is not None
    assert picked.endswith("slm-medium-v1_step2000.pt")
