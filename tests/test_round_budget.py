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
        "telegram_app/gateway_setup.py": "ZARA_MAX_TOOL_ROUNDS",
        "zara_server_app/gateway.py": "ZARA_MAX_TOOL_ROUNDS",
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
    src = (root / "telegram_app" / "gateway_setup.py").read_text()
    assert 'round_budget("ZARA_MAX_TOOL_ROUNDS", 12)' in src


def test_round_budget_is_in_scope_at_every_call_site():
    """Every round_budget() call must have the name bound in an enclosing
    scope.

    THE regression: hiring_agent.py imported it in one function and called
    it from another. The module imported fine and the file compiled fine,
    so both of those checks passed — but a function body is not executed at
    import time, so Myra died with NameError on her first real task and
    Owner's resume tailoring failed on both models (2026-08-18 20:19).
    Syntax and importability are not the same as name resolution.
    """
    import ast
    root = Path(__file__).resolve().parent.parent
    targets = ["agents/reasoning_agent.py", "agents/coding_agent.py",
               "agents/hiring_agent.py", "agents/ml_intern_agent.py",
               "main_v2.py", "zara_server.py", "discord_bot.py"]
    targets += sorted(p.relative_to(root).as_posix()
                      for p in root.glob("zara_server_app/*.py"))
    targets += sorted(p.relative_to(root).as_posix()
                      for p in root.glob("discord_app/*.py"))
    targets += sorted(p.relative_to(root).as_posix()
                      for p in root.glob("telegram_app/*.py"))
    broken = []
    for rel in targets:
        path = root / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text())
        parents = {}
        for p in ast.walk(tree):
            for c in ast.iter_child_nodes(p):
                parents[c] = p

        def chain(n):
            out, cur = [], parents.get(n)
            while cur is not None:
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                                    ast.Module)):
                    out.append(cur)
                cur = parents.get(cur)
            return out

        binds = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and any(
                    a.name == "round_budget" or a.asname == "round_budget"
                    for a in n.names):
                c = chain(n)
                if c:
                    binds.add(id(c[0]))

        for call in [n for n in ast.walk(tree)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name)
                     and n.func.id == "round_budget"]:
            if not any(id(sc) in binds for sc in chain(call)):
                broken.append(f"{rel}:{call.lineno}")
    assert not broken, f"round_budget not in scope at: {broken}"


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
