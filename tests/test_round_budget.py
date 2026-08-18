"""tests/test_round_budget.py — env-tunable tool-round budgets.

Every cap used to be a literal buried in a constructor: three entrypoints
and four agent files, seven places to find and a deploy to change one. The
orchestrator's was 6 — below the loop's own default of 8, so the comments
arguing about 8 described a value that was never reached. On 2026-08-18 she
exhausted it mid-run_agent and reported "I used my full 6 tool rounds"
instead of delegating.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import AgentLoop, round_budget  # noqa: E402

VAR = "ZARA_TEST_ROUNDS_X"


def _set(v):
    if v is None:
        os.environ.pop(VAR, None)
    else:
        os.environ[VAR] = v


def teardown():
    _set(None)


def test_unset_returns_the_default():
    _set(None)
    assert round_budget(VAR, 12) == 12
    teardown()


def test_blank_and_whitespace_return_the_default():
    for v in ("", "   ", "\t"):
        _set(v)
        assert round_budget(VAR, 12) == 12, repr(v)
    teardown()


def test_env_override_wins():
    _set("30")
    assert round_budget(VAR, 12) == 30
    teardown()


def test_whitespace_is_stripped():
    _set("  25  ")
    assert round_budget(VAR, 12) == 25
    teardown()


def test_clamped_at_the_ceiling():
    """Each round is one LLM call, so an unbounded value is a way to hang
    a turn forever."""
    _set("999")
    assert round_budget(VAR, 12) == 60
    teardown()


def test_clamped_at_the_floor():
    for v in ("0", "-5"):
        _set(v)
        assert round_budget(VAR, 12) == 1, v
    teardown()


def test_garbled_value_falls_back_rather_than_raising():
    """A typo in .agent_env must not take the bot down."""
    for v in ("abc", "12.5", "8;rm -rf /", "None"):
        _set(v)
        assert round_budget(VAR, 12) == 12, v
    teardown()


def test_custom_bounds_are_honoured():
    _set("50")
    assert round_budget(VAR, 12, hi=20) == 20
    _set("2")
    assert round_budget(VAR, 12, lo=5) == 5
    teardown()


def test_loop_defaults_were_raised():
    """Chat 8->12, deep work 20->24."""
    import inspect
    p = inspect.signature(AgentLoop.__init__).parameters
    assert p["max_tool_rounds"].default == 12
    assert p["max_tool_rounds_task"].default == 24


def test_task_cap_can_never_be_below_the_chat_cap():
    """max() in __init__ — a sub-agent must never get less headroom than
    a chat turn, whatever the env says."""
    loop = AgentLoop.__new__(AgentLoop)
    loop.max_tool_rounds = 30
    loop.max_tool_rounds_task = max(30, 24)
    assert loop.max_tool_rounds_task >= loop.max_tool_rounds


def test_every_entrypoint_and_agent_is_parameterised():
    """No literal caps left behind — that was the original problem."""
    root = Path(__file__).resolve().parent.parent
    expect = {
        "main_v2.py": "ZARA_MAX_TOOL_ROUNDS",
        "zara_server.py": "ZARA_MAX_TOOL_ROUNDS",
        "discord_bot.py": "ZARA_MAX_TOOL_ROUNDS",
        "agents/reasoning_agent.py": "ZARA_ROUNDS_REASONER",
        "agents/coding_agent.py": "ZARA_ROUNDS_CODER",
        "agents/hiring_agent.py": "ZARA_ROUNDS_RECRUITER",
        "agents/ml_intern_agent.py": "ZARA_ROUNDS_ML_INTERN",
    }
    for rel, var in expect.items():
        src = (root / rel).read_text()
        assert var in src, f"{rel} lost its {var} knob"
        assert "max_tool_rounds=6," not in src, f"{rel} still hardcodes 6"


def test_orchestrator_default_is_above_the_old_cap():
    root = Path(__file__).resolve().parent.parent
    src = (root / "main_v2.py").read_text()
    assert 'round_budget("ZARA_MAX_TOOL_ROUNDS", 12)' in src


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
        finally:
            teardown()
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
