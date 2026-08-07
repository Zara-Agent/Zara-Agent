"""test_orch_planning.py -- Row 3: the orchestrator planning-procedure gate.

Pure tests (no LLM, no gateway): the gated section is present when the flag is
on and absent when off; it teaches the three things the investigation found
missing (self-handled numbered plan, no-silent-truncation at the cap, and
DECOMPOSITION into dependent run_agent tasks via the `after` field).

Run:  python tests/test_orch_planning.py   (from repo root, .agent_env sourced)
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.system_prompt as sp
from core.config import ORCH_PLANNING


SECTION_KEYS = {
    "plan": "ORCHESTRATE MULTI-STEP WORK",
    "numbered_plan": "numbered plan",
    "no_silent_truncate": "never silently truncate",
    "decompose": "DECOMPOSE",
    "after_deps": "after",
    "self_handled": "do YOURSELF",
}


def test_flag_default_on():
    # default must be on (the whole point of the row)
    assert ORCH_PLANNING is True


def test_on_includes_all_keys():
    sp.ORCH_PLANNING = True
    txt = sp._orch_planning_rules()
    for name, key in SECTION_KEYS.items():
        assert key in txt, f"missing {name}: {key!r}"


def test_off_returns_empty():
    sp.ORCH_PLANNING = False
    try:
        assert sp._orch_planning_rules() == ""
    finally:
        sp.ORCH_PLANNING = True  # restore global default


def test_off_then_on_is_back():
    sp.ORCH_PLANNING = False
    assert sp._orch_planning_rules() == ""
    sp.ORCH_PLANNING = True
    assert "ORCHESTRATE MULTI-STEP WORK" in sp._orch_planning_rules()


def test_does_not_claim_more_rounds():
    # the cap is intentional (8->20 was tried+rejected). The rule must NOT
    # promise the model more rounds than it has -- it teaches structure.
    txt = sp._orch_planning_rules()
    assert "more rounds" not in txt.lower()
    assert "raise the cap" not in txt.lower()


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