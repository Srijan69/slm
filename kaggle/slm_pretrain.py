"""
kaggle/slm_pretrain.py
----------------------
Kaggle kernel entry point. This is the ONLY file Kaggle executes; it
bootstraps everything else from GitHub:

  clone public repo -> install missing deps -> restore prior artifacts
  -> train.py --config configs/medium.yaml (auto-resuming)

Session model (12h cap, 30h/week):
  * Everything lives under /kaggle/working/slm, so the corpus, tokenizer
    JSON, uint16 .bin token files, and checkpoints all persist as kernel
    OUTPUT when the session ends.
  * For session N+1, attach session N's kernel output as a data source.
    It appears read-only under /kaggle/input/<slug>/slm/...; this script
    copies checkpoints/ and data/processed/ back into the fresh clone,
    which makes every train.py stage (download, tokenizer, tokenize)
    a no-op except training itself, resumed from the latest checkpoint.

Dependency note: Kaggle's image ships torch with CUDA preinstalled.
Deliberately NOT installing the repo's pinned deps wholesale — a torch
pin would replace the CUDA build with a CPU wheel. Only the packages
train.py imports that Kaggle lacks are installed.

Push from the repo root with:  kaggle kernels push -p kaggle
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Srijan69/slm.git"
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
SLM = WORK / "slm"


def sh(*cmd, cwd=None):
    """Run a command, echoing it, failing the kernel on error."""
    cmd = [str(c) for c in cmd]
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def latest_checkpoint(ckpt_dir: Path):
    """Path (str) of the highest-step *_step<N>.pt in ckpt_dir, else None.

    Highest step, NOT newest mtime: files restored from /kaggle/input
    all share the copy time, so mtime ordering is meaningless.
    """
    best, best_step = None, -1
    for p in ckpt_dir.glob("*_step*.pt"):
        m = re.search(r"_step(\d+)\.pt$", p.name)
        if m and int(m.group(1)) > best_step:
            best_step, best = int(m.group(1)), p
    return str(best) if best is not None else None


def restore_prior_artifacts():
    """Copy a previous session's kernel output (attached as a data source)
    into the fresh clone so train.py's idempotent stages skip themselves."""
    if not INPUT.exists():
        return
    for prior in INPUT.glob("*/slm"):
        for sub in ("checkpoints", "data/processed"):
            src = prior / sub
            if src.exists():
                print(f"[restore] {src} -> {SLM / sub}", flush=True)
                shutil.copytree(src, SLM / sub, dirs_exist_ok=True)


def main():
    if not SLM.exists():
        sh("git", "clone", "--depth=1", REPO, SLM)

    # Only what Kaggle's image is missing (torch/numpy/yaml ship with CUDA).
    sh(sys.executable, "-m", "pip", "install", "-q", "datasets", "regex")

    restore_prior_artifacts()

    cmd = [sys.executable, "train.py", "--config", "configs/medium.yaml"]
    ckpt = latest_checkpoint(SLM / "checkpoints")
    if ckpt is not None:
        print(f"[resume] {ckpt}", flush=True)
        cmd += ["--resume", ckpt]
    sh(*cmd, cwd=SLM)


if __name__ == "__main__":
    main()
