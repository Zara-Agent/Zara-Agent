"""Tests for Gateway._gate_a_bounce — the Gate A bounce-re-run (spec §4).
Verifies the session-deque replacement + exception-restore logic that
py_compile can't catch (off-by-one on `del _turns[-2]`). Uses a fake loop
so no model/turn runs."""

import asyncio
import sys
from collections import deque
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gateway.gateway import Gateway  # noqa: E402


class _Turn:
    """Minimal TurnResult stand-in."""
    def __init__(self, text, tools):
        self.assistant_text = text
        self.tool_calls = tools


class _BTurn:
    """Minimal BufferedTurn stand-in (what session._turns holds)."""
    def __init__(self, user_text="", assistant_text=""):
        self.user_text = user_text
        self.assistant_text = assistant_text


class _FakeLoop:
    """Mimics AgentLoop.run_turn's deque effect: appends a turn carrying the
    returned result's assistant_text. `results` is a list popped per call;
    `raise_on` makes the Nth call raise (tests exception-restore)."""
    def __init__(self, results, raise_on=None):
        self._results = list(results)
        self.raise_on = raise_on
        self.calls = 0
        self.last_nudge = None

    async def run_turn(self, session, user_text, *, ctx=None, on_token=None, nudge=None):
        self.calls += 1
        self.last_nudge = nudge
        if self.raise_on is not None and self.calls == self.raise_on:
            # mimic begin_turn having appended a partial turn before the throw
            session._turns.append(_BTurn(user_text=user_text, assistant_text=""))
            raise RuntimeError("model blew up")
        r = self._results.pop(0)
        session._turns.append(_BTurn(user_text=user_text, assistant_text=r.assistant_text))
        return r


class _Sess:
    def __init__(self, turns):
        self._turns = deque(turns)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _gw(loop):
    g = Gateway.__new__(Gateway)
    g.loop = loop
    return g


def test_bounce_replaces_bad_turn_with_good():
    bad = _Turn("you have 154 skills", [])  # zero tools, a strip-worthy claim
    good = _Turn("you have 229 skills", [{"name": "list_skills", "status": "ok"}])
    sess = _Sess([_BTurn("how many skills do you have", "you have 154 skills")])
    g = _gw(_FakeLoop([good]))
    out = _run(g._gate_a_bounce(sess, "how many skills do you have", bad, None, 1))
    assert out is good
    assert len(sess._turns) == 1                       # bad turn replaced, not duplicated
    assert sess._turns[0].assistant_text == "you have 229 skills"
    assert g.loop.calls == 1


def test_bounce_disabled_killswitch():
    bad = _Turn("you have 154 skills", [])
    sess = _Sess([_BTurn("how many skills", "you have 154 skills")])
    g = _gw(_FakeLoop([]))
    import os
    os.environ["ZARA_RECEIPT_BOUNCE"] = "0"
    try:
        out = _run(g._gate_a_bounce(sess, "how many skills do you have", bad, None, 1))
    finally:
        os.environ["ZARA_RECEIPT_BOUNCE"] = "1"
    assert out is bad
    assert g.loop.calls == 0


def test_no_bounce_when_tool_already_called():
    res = _Turn("you have 229 skills", [{"name": "list_skills", "status": "ok"}])
    sess = _Sess([_BTurn("how many skills", "you have 229 skills")])
    g = _gw(_FakeLoop([]))
    out = _run(g._gate_a_bounce(sess, "how many skills do you have", res, None, 1))
    assert out is res
    assert g.loop.calls == 0


def test_no_bounce_when_no_stripworthy_claim():
    # verifiable intent ("what is your name" matches wiki) but no claim
    res = _Turn("I'm Zara, your assistant", [])
    sess = _Sess([_BTurn("what is your name", "I'm Zara")])
    g = _gw(_FakeLoop([]))
    out = _run(g._gate_a_bounce(sess, "what is your name", res, None, 1))
    assert out is res
    assert g.loop.calls == 0


def test_bounce_loop_failure_restores_deque_and_keeps_original():
    bad = _Turn("you have 154 skills", [])
    sess = _Sess([_BTurn("how many skills", "you have 154 skills")])
    g = _gw(_FakeLoop([], raise_on=1))   # the bounce re-run throws
    out = _run(g._gate_a_bounce(sess, "how many skills do you have", bad, None, 1))
    assert out is bad                                    # original kept
    assert len(sess._turns) == 1                         # partial bounce turn dropped
    assert sess._turns[0].assistant_text == "you have 154 skills"
    assert g.loop.calls == 1


def test_bounce_passes_nudge_to_loop():
    bad = _Turn("it's 31° outside", [])
    good = _Turn("it's 31° in City", [{"name": "weather", "status": "ok"}])
    sess = _Sess([_BTurn("what's the temperature", "it's 31°")])
    loop = _FakeLoop([good])
    g = _gw(loop)
    _run(g._gate_a_bounce(sess, "what's the temperature", bad, None, 1))
    # the fake loop records the nudge via the kwarg; re-run must have set it
    assert loop.calls == 1
    assert loop.last_nudge and "MUST" in loop.last_nudge