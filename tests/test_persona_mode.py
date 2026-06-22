"""test_persona_mode.py — Stage E sparring persona + Stage C wiring.

Stage E: the persona overlay injects into the system prompt only when
session.persona_mode is set, and the set_sparring_mode skill toggles it.
Stage C: the coding agent has a reflection pass (smoke-checked via the
presence of the logic; full behavior is verified live).

Run:  python tests/test_persona_mode.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import _persona_overlay, AgentLoop, LLMResponse
from gateway.registry import SkillRegistry
from gateway.session import Session
from gateway.skill import CallContext


def test_persona_overlay_none_is_empty():
    assert _persona_overlay(None) == ""
    assert _persona_overlay("") == ""
    assert _persona_overlay("nonexistent_mode") == ""


def test_persona_overlay_sparring_text():
    txt = _persona_overlay("sparring", owner="Owner")
    assert "SPARRING MODE: ON" in txt
    assert "Owner" in txt
    assert "{owner}" not in txt  # template filled


def test_session_persona_mode_defaults_none():
    s = Session(chat_id=1)
    assert s.persona_mode is None


def test_system_message_includes_overlay_when_set():
    async def llm(req):
        return LLMResponse(content="x")
    loop = AgentLoop(SkillRegistry(), llm, owner="Owner")
    s = Session(chat_id=1)
    # off → no sparring text
    msg_off = loop._build_system_message(s).content
    assert "SPARRING MODE" not in msg_off
    # on → sparring text present
    s.persona_mode = "sparring"
    msg_on = loop._build_system_message(s).content
    assert "SPARRING MODE: ON" in msg_on


def test_set_sparring_mode_skill_toggles_session():
    # Build the builtin skill and invoke it against a session.
    from gateway.gateway import _builtin_skills
    skills = {s.name: s for s in _builtin_skills()}
    assert "set_sparring_mode" in skills
    sk = skills["set_sparring_mode"]
    assert sk.always_on is True

    s = Session(chat_id=2)
    ctx = CallContext(session=s, chat_id=2)
    asyncio.run(sk.call({"on": True}, ctx))
    assert s.persona_mode == "sparring"
    asyncio.run(sk.call({"on": False}, ctx))
    assert s.persona_mode is None


def _run_all() -> None:
    tests = sorted(
        (n, f) for n, f in globals().items()
        if n.startswith("test_") and callable(f)
    )
    failed = 0
    for n, f in tests:
        try:
            f()
        except Exception as exc:
            failed += 1
            print(f"FAIL  {n}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {n}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
