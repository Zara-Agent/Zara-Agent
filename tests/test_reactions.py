"""test_reactions.py — learn Owner's taste from reactions.

Run:  python tests/test_reactions.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.reactions as rx


def _isolate():
    rx._PREFS_PATH = Path(tempfile.mkdtemp()) / "reaction_prefs.md"


def test_classify():
    assert rx.classify("👍") == "like"
    assert rx.classify("❤️") == "like"
    assert rx.classify("👎") == "dislike"
    assert rx.classify("🤔") == "neutral"
    assert rx.classify("") == "neutral"


def test_record_and_recent():
    _isolate()
    assert rx.record_reaction("👍", "the new portfolio graph is slick") is True
    assert rx.record_reaction("👎", "this verbose error format") is True
    out = rx.recent_reaction_prefs(limit=8)
    assert "👍" in out and "(like)" in out
    assert "portfolio graph" in out
    assert "👎" in out and "(dislike)" in out


def test_empty_emoji_ignored():
    _isolate()
    assert rx.record_reaction("", "whatever") is False
    assert rx.recent_reaction_prefs() == ""


def test_log_is_capped():
    _isolate()
    for i in range(rx._MAX_LINES + 50):
        rx.record_reaction("👍", f"msg {i}")
    lines = rx._PREFS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= rx._MAX_LINES
    # newest retained
    assert f"msg {rx._MAX_LINES + 49}" in lines[-1]


def test_snippet_truncated():
    _isolate()
    rx.record_reaction("🔥", "x" * 500)
    out = rx.recent_reaction_prefs()
    # 160-char snippet cap + framing, nowhere near 500
    assert len(out) < 300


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
