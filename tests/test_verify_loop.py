"""test_verify_loop.py — coder verify-until-green loop.

The reliability upgrade: the coder keeps taking self-review turns until
it has actually run a verification (successful run_command) with no tool
errors, or it exhausts MAX_VERIFY_PASSES (then it reports honestly as
'partial' with a warning). Covers the detection helpers and the loop's
green/partial decision via a fake AgentLoop (no live model).

Run:  python tests/test_verify_loop.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Ensure the claude_code backend is not used during tests
os.environ["ZARA_CODER_BACKEND"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.coding_agent import (
    CodingAgent, _ran_verification, _made_edits, _tc_field,
)


class _FakeResult:
    def __init__(self, *, tool_calls=None, errors=None, rounds=1, text="done"):
        self.tool_calls = tool_calls or []
        self.errors = errors or []
        self.rounds = rounds
        self.assistant_text = text
        self.duration_ms = 1


def _tc(name, status="ok"):
    return {"name": name, "status": status, "args": {}, "error": None}


# ── helpers ─────────────────────────────────────────────────────────


def test_tc_field_dict_and_obj():
    assert _tc_field({"name": "x"}, "name") == "x"
    class O:  # noqa: E701
        name = "y"
    assert _tc_field(O(), "name") == "y"
    assert _tc_field({}, "name", "d") == "d"


def test_ran_verification_true_on_ok_run_command():
    r = _FakeResult(tool_calls=[_tc("edit_file"), _tc("run_command", "ok")])
    assert _ran_verification(r) is True


def test_ran_verification_false_when_run_command_errored():
    r = _FakeResult(tool_calls=[_tc("run_command", "error")])
    assert _ran_verification(r) is False


def test_ran_verification_false_without_run_command():
    r = _FakeResult(tool_calls=[_tc("edit_file"), _tc("read_file")])
    assert _ran_verification(r) is False


def test_made_edits():
    assert _made_edits(_FakeResult(tool_calls=[_tc("write_file")])) is True
    assert _made_edits(_FakeResult(tool_calls=[_tc("read_file")])) is False


# ── the loop (with a fake AgentLoop driving CodingAgent.run_task) ────


class _FakeLoop:
    """Returns a scripted sequence of results across run_turn calls."""
    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.max_tool_rounds = 14
        self.calls = 0

    async def run_turn(self, session, text, ctx=None):
        self.calls += 1
        if self._scripted:
            return self._scripted.pop(0)
        return _FakeResult(text="(no more)")


def _run_task_with(scripted_loop, monkeypatched=None):
    """Drive CodingAgent.run_task but swap in our fake loop + stub the
    gateway plumbing so no model is hit."""
    import agents.coding_agent as mod

    agent = CodingAgent()

    # Minimal fake gateway with a registry that yields a stub skill for
    # every requested coding tool.
    class _StubSkill: ...
    class _Reg:
        def get(self, n): return _StubSkill()
    class _GW:
        registry = _Reg()

    # Patch the lazy imports inside run_task by stubbing the modules it
    # pulls. Easiest: monkeypatch ollama_llm + AgentLoop + SkillRegistry
    # + Session + CallContext via the gateway modules.
    import gateway.gateway as gwmod
    import gateway.agent_loop as almod
    import gateway.registry as regmod
    import gateway.session as sesmod
    import gateway.skill as skmod

    async def _fake_llm(url, **kw): return object()
    orig = {
        "llm": gwmod.ollama_llm,
        "AL": almod.AgentLoop,
        "Reg": regmod.SkillRegistry,
    }
    gwmod.ollama_llm = _fake_llm

    class _RegReal:
        def __init__(self): self._d = {}
        def add(self, s): self._d[id(s)] = s
        def __len__(self): return len(self._d)
        def get(self, n): return None
    regmod.SkillRegistry = _RegReal

    def _AL(*a, **k):
        return scripted_loop
    almod.AgentLoop = _AL

    try:
        return asyncio.run(agent.run_task("do it", context={"gateway": _GW()}))
    finally:
        gwmod.ollama_llm = orig["llm"]
        almod.AgentLoop = orig["AL"]
        regmod.SkillRegistry = orig["Reg"]


def test_green_first_try_no_extra_passes():
    """Edited + verified on the first turn → success, no verify passes."""
    loop = _FakeLoop([
        _FakeResult(tool_calls=[_tc("edit_file"), _tc("run_command", "ok")],
                    text="changed + tests pass"),
    ])
    res = _run_task_with(loop)
    assert res.status == "success", res.status
    assert loop.calls == 1, loop.calls  # no reflection needed
    assert "could not fully verify" not in res.output


def test_unverified_then_verified_loops_until_green():
    """First turn edits but never runs; second turn runs ok → success."""
    loop = _FakeLoop([
        _FakeResult(tool_calls=[_tc("edit_file")], text="wrote it"),
        _FakeResult(tool_calls=[_tc("run_command", "ok")], text="ran, passes"),
    ])
    res = _run_task_with(loop)
    assert res.status == "success", res.status
    assert loop.calls == 2, loop.calls  # one verify pass happened


def test_never_verifies_returns_partial_with_warning():
    """Edits but never manages a successful run → partial + honest note."""
    loop = _FakeLoop([
        _FakeResult(tool_calls=[_tc("edit_file")], text="wrote it"),
        _FakeResult(tool_calls=[_tc("edit_file")], text="still no run"),
        _FakeResult(tool_calls=[_tc("edit_file")], text="nope"),
        _FakeResult(tool_calls=[_tc("edit_file")], text="nope again"),
    ])
    res = _run_task_with(loop)
    assert res.status == "partial", res.status
    assert "could not fully verify" in res.output
    # initial + MAX_VERIFY_PASSES turns
    assert loop.calls == 1 + CodingAgent.MAX_VERIFY_PASSES, loop.calls


def test_readonly_task_no_edits_is_success():
    """A read-only/answer task makes no edits → nothing to verify → success."""
    loop = _FakeLoop([
        _FakeResult(tool_calls=[_tc("read_file"), _tc("grep")],
                    text="here's the answer"),
    ])
    res = _run_task_with(loop)
    assert res.status == "success", res.status
    assert loop.calls == 1, loop.calls
    assert "could not fully verify" not in res.output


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
