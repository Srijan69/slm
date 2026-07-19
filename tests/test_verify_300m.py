"""
tests/test_verify_300m.py
-------------------------
scripts/verify_300m.py must actually measure RAM (a silently-failing psapi
call returns 0.00 GB and makes the fits/doesn't-fit verdict meaningless)
and its verdict must print on a cp1252 Windows console (no unicode).
"""

from scripts.verify_300m import ram_gb, verdict


def test_ram_gb_reports_nonzero_working_set():
    """A live Python+torch process uses far more than 50 MB — 0.00 means
    the psapi call failed silently."""
    cur, peak = ram_gb()
    assert cur > 0.05, f"working set reported as {cur} GB — psapi call failed?"
    assert peak >= cur


def test_verdict_is_ascii_and_correct():
    """Verdict string must be cp1252-safe and say the right thing."""
    fits = verdict(10.0, limit_gb=15.7)
    assert "FITS" in fits
    fits.encode("ascii")  # raises UnicodeEncodeError if ✓-style chars sneak in

    too_big = verdict(20.0, limit_gb=15.7)
    assert "DOES NOT FIT" in too_big
    too_big.encode("ascii")
