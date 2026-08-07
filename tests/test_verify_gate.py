"""test_verify_gate.py — Row 2: the verify-gate must require a PASSING run.

The hole this closes: run_command on a FAILING test (exit 1) returned a plain
"exit_code=1\\n..." string, status stayed "ok", and _ran_verification returned
True -- a failing test counted as "verified". Now _ran_verification requires
exit_code == 0 (falling back to old lenient behavior only when exit_code is
None/unrecorded).

Run:  python tests/test_verify_gate.py   (from repo root, .agent_env sourced)
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.coding_agent import _ran_verification as v


class _R:
    """Minimal stand-in for a TurnResult: just tool_calls."""
    def __init__(self, tcs):
        self.tool_calls = tcs


def _tc(name, status="ok", exit_code=None):
    d = {"name": name, "args": {"command": "pytest x.py"}, "status": status}
    if exit_code is not None:
        d["exit_code"] = exit_code
    return d


def test_passing_test_is_verified():
    assert v(_R([_tc("run_command", "ok", 0)])) is True


def test_failing_test_is_not_verified():
    # THE HOLE: exit_code=1 used to count as verified. Must now be False.
    assert v(_R([_tc("run_command", "ok", 1)])) is False


def test_error_status_not_verified():
    assert v(_R([_tc("run_command", "error")])) is False


def test_invalid_not_verified():
    assert v(_R([_tc("run_command", "invalid")])) is False


def test_unrecorded_exit_falls_back_to_lenient():
    # exit_code absent (older path) -> old lenient behavior, don't regress
    # read-only turns that ran a command but had no exit recorded.
    assert v(_R([_tc("run_command", "ok", None)])) is True


def test_non_verify_command_not_verified():
    assert v(_R([{"name": "read_file", "args": {"path": "x"}, "status": "ok"}])) is False


def test_failing_then_passing_is_verified():
    # a grep that exits 1 then a pytest that exits 0 -> verified (pytest passed)
    assert v(_R([_tc("run_command", "ok", 1), _tc("run_command", "ok", 0)])) is True


def test_only_failing_is_not_verified():
    assert v(_R([_tc("run_command", "ok", 2)])) is False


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