"""test_coder_handoff.py — the hand-to-frontier bridge (#2).

When the free coder (Rhea) hits her ceiling -- returns nothing on a big
task, gets stuck at the round cap, or partial-with-errors -- the coding
agent appends a paste-ready handoff block so Owner can give the task to a
frontier coding agent (Claude Code) instead of faking or stalling. This
tests the pure helper that decides whether a ceiling was hit and builds the
block. No LLM, no gateway.

Run:  python tests/test_coder_handoff.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.coding_agent import _maybe_handoff as h

TASK = "Fix the off-by-one in utils/web_utils.py parse_timeout and add a test."
REPO = "/opt/zara"


def _args(**over):
    base = dict(task=TASK, model="qwen3.5:cloud", rounds=4, max_rounds=14,
                written=["utils/web_utils.py"], n_errors=0, status="success",
                out="done", repo_path=REPO)
    base.update(over)
    return base


def test_verified_success_no_handoff():
    assert h(**_args(status="success")) is None


def test_readonly_answer_no_handoff():
    # read-only answer task: not edited, status success, has real output
    assert h(**_args(status="success", written=[], out="Here's what it does...")) is None


def test_empty_fail_emits_handoff():
    out = "[error] I returned nothing and made no edits — likely a model hiccup on a big task."
    block = h(**_args(out=out, status="success", written=[]))
    assert block is not None
    assert TASK in block


def test_round_cap_emits_handoff():
    block = h(**_args(rounds=14, max_rounds=14, status="partial"))
    assert block is not None
    assert "round cap" in block.lower() or "14/14" in block


def test_partial_with_errors_emits_handoff():
    block = h(**_args(status="partial", n_errors=3))
    assert block is not None


def test_clean_partial_no_handoff():
    # edited, NO errors, just nothing to verify -> not a ceiling, the
    # ⚠️ unverified note already covers it
    assert h(**_args(status="partial", n_errors=0, rounds=4, max_rounds=14)) is None


def test_handoff_contains_model_and_repo():
    block = h(**_args(status="partial", n_errors=2, model="qwen3.5:cloud"))
    assert "qwen3.5:cloud" in block
    assert REPO in block


def test_handoff_contains_task_verbatim():
    block = h(**_args(status="partial", n_errors=1))
    assert TASK in block


def test_empty_task_no_handoff():
    assert h(**_args(task="   ", status="partial", n_errors=1)) is None


def test_handoff_is_copy_paste_block():
    # must be a fenced block Owner can lift wholesale
    block = h(**_args(status="partial", n_errors=1))
    assert block.count("```") >= 2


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