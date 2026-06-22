"""test_repo_map.py — AST repo map (the coder's navigation eyes).

Run:  python tests/test_repo_map.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.repo_map import build_repo_map, _sig
import ast


def _mktree() -> Path:
    d = Path(tempfile.mkdtemp())
    (d / "pkg").mkdir()
    (d / "pkg" / "mod.py").write_text(
        "import os\n"
        "from typing import Optional\n"
        "class Foo:\n"
        "    def bar(self, a, b=1): ...\n"
        "    async def baz(self): ...\n"
        "def top(x, *args, **kw): ...\n",
        encoding="utf-8",
    )
    # a noise dir that must be skipped
    (d / "zara_env").mkdir()
    (d / "zara_env" / "junk.py").write_text("class Should: pass\n", encoding="utf-8")
    return d


def test_maps_classes_functions_imports():
    d = _mktree()
    m = build_repo_map(root=d)
    assert "pkg/mod.py" in m
    assert "class Foo" in m
    assert "bar(self, a, b=…)" in m       # default rendered
    assert "async baz(self)" in m          # async marked
    assert "top(x, *args, **kw)" in m
    assert "os" in m and "typing" in m


def test_skips_noise_dirs():
    d = _mktree()
    m = build_repo_map(root=d)
    assert "zara_env" not in m
    assert "class Should" not in m


def test_subdir_focus():
    d = _mktree()
    m = build_repo_map(root=d, subdir="pkg")
    assert "pkg/mod.py" in m


def test_missing_path_is_error():
    d = _mktree()
    m = build_repo_map(root=d, subdir="nope")
    assert m.startswith("[error]")


def test_max_chars_truncates():
    d = _mktree()
    m = build_repo_map(root=d, max_chars=120)
    assert len(m) <= 400  # header + truncation note, bounded


def test_sig_plain_function():
    tree = ast.parse("def f(a, b=2, *c, d, **e): ...")
    fn = tree.body[0]
    assert _sig(fn) == "f(a, b=…, *c, d=…, **e)"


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
