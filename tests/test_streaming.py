"""tests/test_streaming.py — token-streaming for the main loop (roadmap §1.3).

Covers:
  - round-1 streaming: every content chunk reaches on_token, and the loop's
    final assistant_text equals the joined chunks (no tools).
  - tool-call sentinel: when round 1 emits a tool call, run_turn fires
    on_token(None) exactly once and round 2+ buffer (on_token not called
    with round-2 text).
  - finalize chunking: _chunk_text (the writer's >3900 finalize path) splits a
    long reply into <=3900-char chunks, all non-empty, no data loss.

The writer debounce (250ms) and the telethon edit lifecycle live in the
nested _streamed_reply inside main_v2.run(); they are exercised by live
verification, not here (they cannot be imported without running the bot).
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AGENT_DATA_DIR", "/tmp/zara_test_data")

from gateway import Skill, SkillRegistry, Session, AgentLoop, LLMResponse  # noqa
from gateway.gateway import _chunk_text  # noqa

# The tool-call fence tags are constructed from chr() so the literal tags
# never appear in this source file (keeps the parser and grep clean).
_F = chr(60) + "tool_call" + chr(62)
_FC = chr(60) + "/" + "tool_call" + chr(62)


def make_mock_llm_stream(turns):
    """Mock LLM that streams. Each turn is a list[str] of chunks (or a single
    str). When on_token is given, fires `await on_token(c)` per chunk then
    returns LLMResponse(content=''.join(chunks)). When on_token is None,
    returns the full LLMResponse without firing (mirrors the non-stream path
    that run_turn uses for rounds > 1)."""
    queue = [t if isinstance(t, list) else [t] for t in turns]
    idx = {"i": 0}

    async def call(req, on_token=None):
        if idx["i"] >= len(queue):
            raise RuntimeError(
                f"mock stream: no more canned turns (called {idx['i'] + 1})")
        chunks = queue[idx["i"]]
        idx["i"] += 1
        content = "".join(chunks)
        if on_token is not None:
            for c in chunks:
                await on_token(c)
        return LLMResponse(content=content)
    return call


def _echo_registry():
    reg = SkillRegistry()

    def echo(args, *, ctx):
        return f"ECHO:{args['text']}"

    reg.add(Skill(
        "echo", "echo a string",
        {"properties": {"text": {"type": "string"}}, "required": ["text"]},
        echo, always_on=True,
    ))
    return reg


def test_streaming_round1_no_tools():
    """Round 1 streams every chunk; no tool calls; assistant_text == joined."""
    chunks = ["hello", " how", " can", " I", " help?"]
    mock = make_mock_llm_stream([chunks])
    pushed = []

    async def on_token(c):
        pushed.append(c)

    loop = AgentLoop(SkillRegistry(), mock, model="test")
    result = asyncio.run(loop.run_turn(Session(chat_id=1), "hi", on_token=on_token))
    assert pushed == chunks, pushed
    assert None not in pushed  # no sentinel — no tool calls
    assert result.assistant_text == "".join(chunks)
    assert result.rounds == 1
    assert result.tool_calls == []


def test_streaming_round1_tool_calls_sentinel():
    """Round 1 streams a tool call -> on_token(None) sentinel fires once;
    round 2 (final text) buffers -> on_token NOT called with round-2 text."""
    reg = _echo_registry()
    tool_chunk = _F + '\n{"name": "echo", "arguments": {"text": "hi"}}\n' + _FC
    mock = make_mock_llm_stream([
        [tool_chunk],   # round 1: a tool call (streamed)
        ["done!"],      # round 2: final text (must NOT stream)
    ])
    events = []

    async def on_token(c):
        events.append(c)

    loop = AgentLoop(reg, mock, model="test")
    result = asyncio.run(loop.run_turn(Session(chat_id=1), "echo hi", on_token=on_token))
    # round 1 streamed the tool-call chunk verbatim
    assert events[0] == tool_chunk, events
    # sentinel fired exactly once
    assert events.count(None) == 1, events
    # round 2 final text was buffered -> never pushed
    assert "done!" not in events, events
    assert result.assistant_text == "done!"
    assert result.rounds == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "echo"


def test_streaming_off_path_unchanged():
    """on_token=None (the default / kill-switch path): run_turn must not ask
    the LLM to stream. A mock that records whether on_token was passed asserts
    round 1 is called with on_token=None when run_turn is given no on_token."""
    reg = _echo_registry()
    tool_chunk = _F + '\n{"name": "echo", "arguments": {"text": "hi"}}\n' + _FC
    calls = {"round": 0, "streamed": False}

    async def mock(req, on_token=None):
        calls["round"] += 1
        if on_token is not None:
            calls["streamed"] = True
        if calls["round"] == 1:
            return LLMResponse(content=tool_chunk)
        return LLMResponse(content="done!")

    loop = AgentLoop(reg, mock, model="test")
    result = asyncio.run(loop.run_turn(Session(chat_id=1), "echo hi"))
    assert result.rounds == 2
    assert result.assistant_text == "done!"
    assert calls["streamed"] is False, "run_turn streamed when on_token was None"


def test_chunk_text_splits_long_finalize():
    """The writer's >3900 finalize path uses _chunk_text. A long reply with no
    paragraph breaks hard-slices into chunks each <=3900, all non-empty, and
    nothing is dropped."""
    text = "alpha beta gamma " * 700  # ~11200 chars, no double-newlines
    chunks = _chunk_text(text, 3900)
    assert len(chunks) >= 3, len(chunks)
    assert all(c and len(c) <= 3900 for c in chunks), [len(c) for c in chunks]
    assert "".join(chunks) == text  # no data loss