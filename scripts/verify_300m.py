"""
scripts/verify_300m.py
----------------------
Phase 2 verification: prove one 300M forward/backward + optimizer step
runs on this machine (CPU-only, 15.7 GB RAM), and measure tokens/sec
+ peak RAM. Run: python -m scripts.verify_300m
"""

import ctypes
import time
from ctypes import wintypes

import torch
import torch.nn as nn

from model.config import SLMConfig
from model.transformer import SLM


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


# Explicit prototypes: without HANDLE restype/argtypes, ctypes truncates the
# 64-bit pseudo-handle from GetCurrentProcess() to a 32-bit int, the psapi
# call fails silently, and every reading comes back 0.00 GB.
_kernel32 = ctypes.WinDLL("kernel32")
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_psapi = ctypes.WinDLL("psapi")
_psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


def ram_gb() -> tuple[float, float]:
    """(current, peak) working set in GB for this process."""
    c = PROCESS_MEMORY_COUNTERS()
    c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    ok = _psapi.GetProcessMemoryInfo(
        _kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb
    )
    if not ok:
        raise ctypes.WinError()   # fail loudly, never report a bogus 0.00
    return c.WorkingSetSize / 1e9, c.PeakWorkingSetSize / 1e9


def verdict(peak_gb: float, limit_gb: float = 15.7) -> str:
    """ASCII-only verdict line (cp1252 Windows consoles choke on ✓/✗)."""
    if peak_gb < limit_gb:
        return f"peak RAM {peak_gb:.2f} GB < {limit_gb} GB - FITS"
    return f"peak RAM {peak_gb:.2f} GB >= {limit_gb} GB - DOES NOT FIT"


def main():
    cfg = SLMConfig.from_yaml("configs/medium.yaml")
    B = cfg.training.batch_size
    T = cfg.model.context_length

    print(f"\n=== 300M local verification (B={B}, T={T}, "
          f"grad_ckpt={cfg.model.use_gradient_checkpointing}) ===\n")

    t0 = time.time()
    model = SLM(cfg.model)
    model.train()
    cur, peak = ram_gb()
    print(f"[init]      {model.count_parameters():,} params "
          f"in {time.time()-t0:.1f}s | RAM {cur:.2f} GB")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    tokens = torch.randint(0, cfg.model.vocab_size, (B, T + 1))
    x, y = tokens[:, :-1], tokens[:, 1:]

    for step in (1, 2):
        t0 = time.time()
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        loss.backward()
        dt = time.time() - t0
        cur, peak = ram_gb()
        print(f"[fwd+bwd {step}] {dt:.1f}s | {B*T/dt:.0f} tok/s | "
              f"loss {loss.item():.3f} | RAM {cur:.2f} GB (peak {peak:.2f})")

    t0 = time.time()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    dt = time.time() - t0
    cur, peak = ram_gb()
    print(f"[adamw]     {dt:.1f}s | RAM {cur:.2f} GB (peak {peak:.2f})")

    print(f"\n=== RESULT: {verdict(peak)} ===")


if __name__ == "__main__":
    main()
