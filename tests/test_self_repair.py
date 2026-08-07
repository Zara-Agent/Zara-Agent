"""test_self_repair.py — Row 5: _ceiling_hit detects genuine ceilings.

The self-repair reframe should fire ONLY on a real ceiling (empty reply / round
cap / partial-with-errors), NOT on a clean partial (edited, no errors) or a
verified success. Tests the pure detector -- no LLM, no gateway.

Run:  python tests/test_self_repair.py   (from repo root, .agent_env sourced)
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.coding_agent import _ceiling_hit as c


class _R:
    def __init__(self, text="", rounds=1, errors=None, tool_calls=None):
        self.assistant_text = text
        self.rounds = rounds
        self.errors = errors or []
        self.tool_calls = tool_calls or []


MAXR = 14


def test_empty_reply_is_ceiling():
    assert c(_R(text="", rounds=1), MAXR, []) == "empty"


def test_empty_with_written_is_not_empty_ceiling():
    # wrote a file (so the run_task `written` accumulator is populated) but
    # produced no assistant text -> NOT "empty": there is real work. run_task
    # populates `written` from the write_file tool_calls BEFORE calling
    # _ceiling_hit, so we pass written=["x.py"] to match reality.
    r = _R(text="", rounds=1)
    assert c(r, MAXR, ["x.py"]) != "empty"


def test_round_cap_is_ceiling():
    assert c(_R(text="did stuff", rounds=14), MAXR, []) == "round-cap"


def test_partial_with_errors_is_ceiling():
    r = _R(text="edited", rounds=3, errors=["boom"],
           tool_calls=[{"name": "edit_file", "args": {"path": "x"}, "status": "ok"}])
    assert c(r, MAXR, []) == "partial-errors"


def test_clean_partial_is_not_ceiling():
    # edited, NO errors, just not verified -> not a ceiling (unverified note covers it)
    r = _R(text="edited", rounds=3,
           tool_calls=[{"name": "edit_file", "args": {"path": "x"}, "status": "ok"}])
    assert c(r, MAXR, []) is None


def test_verified_success_not_ceiling():
    r = _R(text="done", rounds=2)
    assert c(r, MAXR, []) is None


def test_readonly_answer_not_ceiling():
    # no edits, has text, no errors -> not a ceiling
    r = _R(text="here is the answer", rounds=1)
    assert c(r, MAXR, []) is None


def _run_all():
    g = globals()
    tests = [(n, g[n]) for n in sorted(g) if n.startswith("test_")]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERR   {name}: {e!r}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)