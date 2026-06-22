"""test_control_tokens.py — strip leaked reasoning/harmony tokens.

Some models (gemma's cloud build, harmony-format models) leak channel/
thinking markers into their final text. Owner saw a reply literally start
with ``<thought\\n<channel|>Found a few good ones…``. _strip_control_tokens
must remove those without eating real prose (or math like ``3 < 5``).

Run:  python tests/test_control_tokens.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import _strip_control_tokens as s


def test_the_real_leak_owner_saw():
    raw = "<thought\n<channel|>Found a few good ones. Most debate privacy vs performance."
    assert s(raw) == "Found a few good ones. Most debate privacy vs performance."


def test_wellformed_harmony_header():
    assert s("<|channel|>final<|message|>Here is your answer.") == "Here is your answer."


def test_closed_thought_block():
    assert s("<thought>let me think</thought>The real reply.") == "The real reply."


def test_plain_text_untouched():
    assert s("Normal reply, no tokens at all.") == "Normal reply, no tokens at all."


def test_math_comparisons_untouched():
    assert s("Is 3 < 5 and 9 > 2? yes.") == "Is 3 < 5 and 9 > 2? yes."


def test_empty_and_none():
    assert s("") == ""
    assert s(None) is None


def test_no_angle_bracket_fast_path():
    assert s("just words here") == "just words here"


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
