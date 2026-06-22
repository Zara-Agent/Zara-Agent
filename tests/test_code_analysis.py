"""test_code_analysis.py — native dead-code + complexity (archaeologist).

Run:  python tests/test_code_analysis.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.code_analysis import find_dead_code, score_complexity, _complexity, _band
import ast


def _tree() -> Path:
    d = Path(tempfile.mkdtemp())
    (d / "a.py").write_text(
        "def used_fn():\n    return 1\n"
        "def dead_fn():\n    return 2\n"          # never referenced
        "class UsedClass: pass\n"
        "class DeadClass: pass\n",                 # never referenced
        encoding="utf-8",
    )
    (d / "b.py").write_text(
        "from a import used_fn\n"
        "x = used_fn()\n"
        "obj = UsedClass()\n",                      # references UsedClass by name
        encoding="utf-8",
    )
    return d


def test_dead_code_flags_unreferenced():
    d = _tree()
    rep = find_dead_code(root=d)
    assert "dead_fn" in rep
    assert "DeadClass" in rep
    # used ones must NOT be flagged
    assert "used_fn" not in rep.split("candidates")[-1] or "`used_fn`" not in rep
    assert "`UsedClass`" not in rep


def test_dead_code_caveat_present():
    d = _tree()
    rep = find_dead_code(root=d)
    assert "CANDIDATES" in rep and "dynamic" in rep.lower()


def test_dead_code_whitelist_and_tests_excluded():
    d = Path(tempfile.mkdtemp())
    (d / "m.py").write_text(
        "def main(): pass\n"          # whitelisted entrypoint
        "def test_foo(): pass\n"      # pytest-collected
        "def really_dead(): pass\n",
        encoding="utf-8",
    )
    rep = find_dead_code(root=d)
    assert "`main`" not in rep
    assert "test_foo" not in rep
    assert "really_dead" in rep


def test_complexity_counts_branches():
    fn = ast.parse(
        "def f(x):\n"
        "    if x: pass\n"
        "    for i in range(x):\n"
        "        if i: pass\n"
        "    return x and True\n"
    ).body[0]
    # base 1 + if + for + if + bool(and) = 5
    assert _complexity(fn) == 5, _complexity(fn)


def test_complexity_bands():
    assert _band(1) == "Simple"
    assert _band(8) == "Moderate"
    assert _band(15) == "Complex"
    assert _band(40) == "Very Complex"


def test_complexity_report_ranks_desc():
    d = Path(tempfile.mkdtemp())
    (d / "c.py").write_text(
        "def simple(): return 1\n"
        "def hairy(x):\n"
        "    if x:\n"
        "        for i in x:\n"
        "            if i:\n"
        "                while i: i -= 1\n"
        "    return x\n",
        encoding="utf-8",
    )
    rep = score_complexity(root=d, top_n=10)
    assert rep.index("hairy") < rep.index("simple"), rep


def test_missing_path_error():
    d = _tree()
    assert find_dead_code(root=d, subdir="nope").startswith("[error]")
    assert score_complexity(root=d, subdir="nope").startswith("[error]")


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
