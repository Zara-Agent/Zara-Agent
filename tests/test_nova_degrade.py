"""Nova's 2026-08-23 22:00 briefing failure chain.

The run died in four steps, and each of these tests pins one of them:

  22:00  nemotron-3-ultra burned all 24 rounds and ended by emitting a
         <tool_call> blob as its FINAL ASSISTANT TEXT.
  22:10  the retry ladder sent her to gpt-oss:120b-cloud -- a :cloud model,
         on a weekly-capped account.
  22:17  that model 502'd mid-run, so ollama_llm degraded to qwen3:0.6b...
  22:17  ...which answered the last tool result (a 404) instead of the task,
         and the 93-char stub shipped as status=success.
"""
import asyncio
import inspect

import pytest

from agents.subagent_base import _FALLBACK_MODELS, _looks_empty
from gateway.agent_loop import LLMRequest
from gateway.gateway import ollama_llm


class _Res:
    def __init__(self, output, status="success"):
        self.output = output
        self.status = status


# ── the ladder must not point at :cloud ───────────────────────────────────
def test_ml_intern_ladder_has_no_cloud_models():
    ladder = _FALLBACK_MODELS["ml_intern"]
    assert ladder, "ml_intern must still have a fallback ladder"
    assert not [m for m in ladder if m.endswith(":cloud")], ladder


def test_ml_intern_ladder_does_not_repeat_the_primary():
    # SubAgentRunner swaps self.model per attempt; a ladder entry equal to the
    # primary would burn an attempt re-running the model that just failed.
    ladder = _FALLBACK_MODELS["ml_intern"]
    assert len(ladder) == len(set(ladder)), "ladder lists a model twice"
    # the runner filters `m != primary` per attempt (subagent_base), so the live
    # primary may appear in the table without being retried.
    import inspect, agents.subagent_base as sab
    assert "m != primary" in inspect.getsource(sab.SubAgentRunner)


# ── a tool call emitted as prose is not an answer ─────────────────────────
def test_leaked_tool_call_counts_as_empty():
    leaked = ('<tool_call>\n{"name": "web_fetch", "arguments": '
              '{"url": "https://www.theregister.com/x"}}\n</tool_call>')
    assert _looks_empty(_Res(leaked))


def test_bare_json_tool_call_counts_as_empty():
    assert _looks_empty(_Res('{"name": "web_search", "arguments": {"q": "x"}}'))


def test_prose_mentioning_tool_calls_is_kept():
    # The false positive that matters: an agent explaining its own tooling.
    real = ("I tried web_fetch on three URLs and all returned 404. The "
            "<tool_call> syntax in the log below is what the model emitted "
            "instead of prose, which is why the run failed.")
    assert not _looks_empty(_Res(real))


def test_normal_briefing_is_kept():
    assert not _looks_empty(_Res(
        "**Top 3 ML/AI Findings**\n\n1. DiffusionGemma hits 1,500 tok/s "
        "- https://example.com/a\n2. BenchLM adds 399 models - "
        "https://example.com/b"))


# ── the degrade path must be opt-out-able ─────────────────────────────────
def test_ollama_llm_accepts_the_kwarg():
    sig = inspect.signature(ollama_llm)
    assert "fallback_model" in sig.parameters
    assert sig.parameters["fallback_model"].kind is inspect.Parameter.KEYWORD_ONLY


def test_subagent_optout_raises_instead_of_degrading(monkeypatch):
    """fallback_model=None must let the connection error propagate.

    Nova's briefing needs a raised error here: SubAgentRunner only advances
    the retry ladder when the attempt fails. Degrading silently produced a
    'success' instead, which is how the 93-char stub reached Owner.

    Port 9 (discard) is closed, so the POST raises a real aiohttp
    ClientError -- the same exception class the 502 arrived as.
    """
    monkeypatch.setenv("OLLAMA_FALLBACK_MODEL", "qwen3:0.6b")

    async def _go():
        call = await ollama_llm("http://127.0.0.1:9/api/chat",
                                fallback_model=None)
        req = LLMRequest(model="some-cloud-model",
                         messages=[{"role": "user", "content": "hi"}])
        return await call(req)

    # (a model the live shim cannot route, so only the dead port 9 is tried)
    with pytest.raises(Exception):
        asyncio.run(_go())


def test_default_path_still_tries_to_degrade(monkeypatch):
    """Zara's chat path is unchanged.

    With no kwarg the factory reads OLLAMA_FALLBACK_MODEL, so the failing
    call attempts the fallback model too. Both hosts are dead here, so it
    still raises -- but it must raise having TRIED the fallback, which the
    log line proves.
    """
    monkeypatch.setenv("OLLAMA_FALLBACK_MODEL", "qwen3:0.6b")
    seen = []

    async def _go():
        call = await ollama_llm("http://127.0.0.1:9/api/chat")
        req = LLMRequest(model="some-cloud-model",
                         messages=[{"role": "user", "content": "hi"}])
        return await call(req)

    import logging

    class _Grab(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    lg = logging.getLogger("gateway.gateway")
    h = _Grab()
    lg.addHandler(h)
    try:
        with pytest.raises(Exception):
            asyncio.run(_go())
    finally:
        lg.removeHandler(h)

    assert any("degrading to local qwen3:0.6b" in m for m in seen), seen
