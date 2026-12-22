"""The recency guard: "what's the latest X" must not be answered from weights.

2026-08-23 11:10, both turns rounds=1 tools=0 in ~2.5s, while Bleach TYBW
Cour 4 Ep 5 had aired on 2026-08-22:

    "what chapter does the newest bleach tybw cour4 ep is?"
      -> "cour 3 (ep 27-39) july 2024 mein khatam hua tha..."
    "what is the latest episode"
      -> "cour 3 ka last episode -- episode 39 -- july 2024 mein aaya tha."

The delegation guard does not cover it (not work-shaped) and the agent_loop
grounding guard does not either (no claimed action). This closes the gap.
"""
import asyncio

import pytest

from gateway.legacy_guards import (RECENCY_RX, RECENCY_SUBJECT_RX,
                                   enforce_recency)


class _Result:
    def __init__(self, text, tool_calls=None):
        self.assistant_text = text
        self.tool_calls = tool_calls or []


class _Skill:
    def __init__(self, out="1. Bleach TYBW Cour 4 Episode 5 aired Aug 22 2026"):
        self.out = out
        self.calls = []

    async def call(self, args, ctx=None):
        self.calls.append(args)
        return self.out


class _Registry:
    def __init__(self, skill):
        self._s = skill

    def get(self, name):
        return self._s if name == "web_search" else None


class _Gateway:
    def __init__(self, skill, llm=None):
        self.registry = _Registry(skill)
        self.config = type("C", (), {"model": "m"})()
        if llm:
            self.loop = type("L", (), {})()
            # instance attribute, NOT a class body entry -- a function in a
            # class body binds as a method and would receive self.
            self.loop.llm = llm
        else:
            self.loop = None


def _run(gw, result, text):
    return asyncio.run(enforce_recency(
        gateway=gw, result=result, user_text=text, ctx=None, chat_id=123456789))


# ── the trigger ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("msg", [
    "latest ep konsa h",
    "what chapter does the newest bleach tybw cour4 ep is?",
    "bleach ka naya episode kab aaya",
    "most recent chapter of one piece?",
])
def test_current_state_questions_match(msg):
    assert RECENCY_RX.search(msg) and RECENCY_SUBJECT_RX.search(msg), msg


@pytest.mark.parametrize("msg", [
    "who wrote bleach",              # stable fact — a search is wasted
    "explain the soul society arc",   # stable fact
    "mujhe naya laptop chahiye",      # "naya" but not a lookup
    "kaise ho",                       # chit-chat
])
def test_non_recency_messages_do_not_match(msg):
    assert not (RECENCY_RX.search(msg) and RECENCY_SUBJECT_RX.search(msg)), msg


# ── firing behaviour ──────────────────────────────────────────────────────
def test_fires_and_rewrites_when_zero_tools_ran():
    skill = _Skill()

    async def llm(req):
        return type("R", (), {"content": "cour 4 ep 5 aa gaya, 22 aug ko 🔥"})()

    gw = _Gateway(skill, llm=llm)
    r = _Result("cour 3 ka last episode july 2024 mein aaya tha.")
    assert _run(gw, r, "latest ep konsa h") is True
    assert skill.calls, "should have searched"
    assert "cour 4 ep 5" in r.assistant_text
    assert "july 2024" not in r.assistant_text


def test_does_not_fire_when_she_already_used_tools():
    """The important false positive: never second-guess a turn that worked."""
    skill = _Skill()
    gw = _Gateway(skill)
    r = _Result("cour 4 ep 5", tool_calls=[{"name": "web_search"}])
    assert _run(gw, r, "latest ep konsa h") is False
    assert not skill.calls


def test_does_not_fire_on_a_stable_fact_question():
    skill = _Skill()
    gw = _Gateway(skill)
    r = _Result("Tite Kubo.")
    assert _run(gw, r, "who wrote bleach") is False
    assert not skill.calls


def test_appends_results_when_no_llm_is_available():
    """Degraded path: still must not leave the stale answer standing alone."""
    gw = _Gateway(_Skill())
    r = _Result("july 2024 wala answer")
    assert _run(gw, r, "latest ep konsa h") is True
    assert "Aug 22 2026" in r.assistant_text


def test_search_failure_leaves_the_reply_untouched():
    class _Boom(_Skill):
        async def call(self, args, ctx=None):
            raise RuntimeError("network down")

    gw = _Gateway(_Boom())
    r = _Result("original")
    assert _run(gw, r, "latest ep konsa h") is False
    assert r.assistant_text == "original"


def test_empty_search_result_does_not_blank_the_reply():
    gw = _Gateway(_Skill(out="[error] search failed"))
    r = _Result("original")
    assert _run(gw, r, "latest ep konsa h") is False
    assert r.assistant_text == "original"
