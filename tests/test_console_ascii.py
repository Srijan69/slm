"""
tests/test_console_ascii.py
---------------------------
Windows consoles default to cp1252, which cannot encode characters like
'→' (right arrow) or '✓' (check mark) — printing them raises
UnicodeEncodeError and kills the pipeline mid-run (this actually crashed
the wikitext-tiny smoke run inside download_and_save).

Guard: every string literal inside a print(...) call, in every production
module, must be pure ASCII. Comments and docstrings are exempt — they are
never written to the console.
"""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".venv", "tests", "__pycache__", ".git"}


def production_py_files():
    for p in REPO.rglob("*.py"):
        if not SKIP_DIRS.intersection(part for part in p.relative_to(REPO).parts):
            yield p


def non_ascii_print_literals(path: Path):
    """Yield (lineno, literal) for every non-ASCII string constant that
    appears inside a print(...) call (plain strings and f-string parts)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                try:
                    sub.value.encode("ascii")
                except UnicodeEncodeError:
                    yield sub.lineno, sub.value


def test_print_literals_are_ascii_only():
    violations = [
        f"{path.relative_to(REPO)}:{lineno}: {literal!r}"
        for path in production_py_files()
        for lineno, literal in non_ascii_print_literals(path)
    ]
    assert not violations, (
        "Non-ASCII in print() literals crashes cp1252 Windows consoles "
        "(UnicodeEncodeError). Replace with ASCII:\n" + "\n".join(violations)
    )
