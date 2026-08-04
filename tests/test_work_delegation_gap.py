"""tests/test_work_delegation_gap.py — analysis questions must route too.

enforce_work_delegation documented firing on "a builder tool OR a work
request", but only ever checked the builder tool; WORK_REQUEST_RX sat defined
and unused after the legacy_guards refactor. So "why does the morning briefing
fire twice?" never reached the coder — she answered it herself, spending all
20 rounds on read_file and returning nothing (measured 2026-08-05).
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.legacy_guards import enforce_work_delegation  # noqa: E402


class _Skill:
    def __init__(self):
        self.calls = []

    async def call(self, args, ctx=None):
        self.calls.append(args)
        return "started"


class _Registry:
    def __init__(self, skill):
        self._skill = skill

    def get(self, name):
        return self._skill if name == "run_agent" else None


class _Gateway:
    def __init__(self):
        self.skill = _Skill()
        self.registry = _Registry(self.skill)

    def _compose_delegation_task(self, text, chat_id):
        return text


class _Result:
    def __init__(self, tools=(), text="here's my answer"):
        self.tool_calls = [{"name": n} for n in tools]
        self.assistant_text = text


def _fire(text, tools=(), chat_id=1):
    gw = _Gateway()
    fired = asyncio.run(enforce_work_delegation(
        gateway=gw, result=_Result(tools), user_text=text,
        ctx=None, chat_id=chat_id))
    return fired, gw.skill.calls


def test_analysis_question_now_routes():
    """THE regression: no builder tool, but it is clearly work."""
    fired, calls = _fire("why does the morning briefing fire twice?")
    assert fired is True, "analysis question did not route"
    assert calls and calls[0]["agent_name"], calls


def test_decision_question_routes():
    fired, _ = _fire("should i use sqlite or postgres for this?")
    assert fired is True


def test_builder_tool_still_routes():
    """The original behaviour must survive."""
    fired, _ = _fire("make me a helper", tools=["write_file"])
    assert fired is True


def test_run_agent_already_called_does_not_double_fire():
    fired, calls = _fire("fix the parser", tools=["run_agent"])
    assert fired is False and not calls


def test_casual_chat_never_routes():
    for msg in ("hey", "haha nice", "kaise ho", "thanks!"):
        fired, _ = _fire(msg)
        assert fired is False, msg


def test_no_chat_id_never_routes():
    fired, _ = _fire("fix the parser", chat_id=0)
    assert fired is False


def test_reply_is_replaced_with_honest_handoff():
    gw = _Gateway()
    res = _Result(text="The problem is probably old cron jobs.")
    asyncio.run(enforce_work_delegation(
        gateway=gw, result=res, user_text="why does the briefing fire twice?",
        ctx=None, chat_id=1))
    assert "probably old cron" not in res.assistant_text, res.assistant_text


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
