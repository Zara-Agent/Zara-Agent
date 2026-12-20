"""test_blank_fallback.py — blank model reply falls back to a configured
alternate model instead of burning all tool rounds.

Run:  python tests/test_blank_fallback.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import AgentLoop, LLMRequest, LLMResponse  # noqa: E402


class _Session:
    chat_id = 123456789
    fast_mode = False
    model_override = None
    active_mode = "chat"
    tool_allowlist = None

    def begin_turn(self, text):
        return type("Turn", (), {"user_text": text, "assistant_text": "",
                                 "user_ts": 0, "assistant_ts": 0})()

    def recent_turns(self):
        return []

    def new_turn_id(self):
        return "test"

    def system_extras_text(self):
        return ""


class _Registry:
    def get(self, name):
        return None

    def all(self):
        return []

    def specs_for_mode(self, mode):
        return []

    def long_tail(self):
        return []


def _run_one(model_seq, max_tool_rounds=12, session=None):
    """Run one turn with a mock LLM that yields responses from model_seq."""
    calls = {"n": 0, "models": []}

    async def llm(req):
        calls["n"] += 1
        calls["models"].append(req.model)
        idx = min(calls["n"] - 1, len(model_seq) - 1)
        content, tool_calls = model_seq[idx]
        return LLMResponse(content=content, tool_calls_raw=tool_calls,
                           model=req.model, prompt_tokens=100, completion_tokens=0,
                           duration_ms=100)

    loop = AgentLoop(registry=_Registry(), llm=llm, model="primary-model",
                     max_tool_rounds=max_tool_rounds)
    session = session or _Session()
    result = asyncio.run(loop._run_turn_once(session, "test message"))
    return result, calls, session


def test_blank_then_content_on_primary_model():
    """Blank reply retried on same model and succeeds — no fallback needed."""
    model_seq = [("", []), ("Hello!", [])]
    result, calls, _ = _run_one(model_seq)
    assert result.assistant_text == "Hello!", result.assistant_text
    assert calls["n"] == 2, calls["n"]
    assert all(m == "primary-model" for m in calls["models"]), calls["models"]
    print("PASS test_blank_then_content_on_primary_model")


def test_blank_then_fallback_model():
    """Blank twice, then fallback model (ZARA_BLANK_FALLBACK_MODEL) answers."""
    os.environ["ZARA_BLANK_FALLBACK_MODEL"] = "fallback-model:cloud"
    try:
        model_seq = [("", []), ("", []), ("Hello from fallback!", [])]
        result, calls, session = _run_one(model_seq)
        assert result.assistant_text == "Hello from fallback!", result.assistant_text
        assert calls["n"] == 3, calls["n"]
        assert calls["models"] == ["primary-model", "primary-model", "fallback-model:cloud"], calls["models"]
        # The override must be cleared after the turn
        assert session.model_override is None
        print("PASS test_blank_then_fallback_model")
    finally:
        del os.environ["ZARA_BLANK_FALLBACK_MODEL"]


def test_blank_fallback_not_used_when_override_set():
    """When session.model_override is already set, we don't swap to fallback."""
    os.environ["ZARA_BLANK_FALLBACK_MODEL"] = "fallback-model:cloud"
    try:
        session = _Session()
        session.model_override = "forced-model:cloud"
        model_seq = [("", []), ("", [])]
        result, calls, _ = _run_one(model_seq, session=session)
        # Both calls used the override model (no swap to fallback)
        assert calls["n"] == 2, calls["n"]
        assert all(m == "forced-model:cloud" for m in calls["models"]), calls["models"]
        print("PASS test_blank_fallback_not_used_when_override_set")
    finally:
        del os.environ["ZARA_BLANK_FALLBACK_MODEL"]


def test_no_fallback_env_var_means_no_swap():
    """Without ZARA_BLANK_FALLBACK_MODEL, blank retries stay on the same model
    and the turn ends with an unfinished reply (two blank calls, then give up)."""
    os.environ.pop("ZARA_BLANK_FALLBACK_MODEL", None)
    model_seq = [("", []), ("", []), ("Hello!", [])]
    result, calls, _ = _run_one(model_seq)
    # Only 2 calls happen (round 1: blank + retry blank), then we break out.
    # The third "Hello!" is never reached because the loop breaks after round 1.
    assert calls["n"] == 2, calls["n"]
    assert all(m == "primary-model" for m in calls["models"]), calls["models"]
    print("PASS test_no_fallback_env_var_means_no_swap")


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)