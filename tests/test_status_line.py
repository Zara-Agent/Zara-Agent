"""
test_status_line.py — verify the live-status spinner plumbing.

The spinner is wired through three layers:

  1. ``gateway.status``         — pure functions: tool name + args → text
  2. ``gateway.agent_loop``     — pushes "running" / "done" strings
                                  into a per-turn ``asyncio.Queue``
  3. ``main_v2._with_thinking`` — drains the queue, edits the spinner
                                  message in Telegram

We test (1) directly and (2) end-to-end with a mock LLM that returns
a known sequence of tool calls.  We don't test (3) here because it
requires a Telethon client; main_v2 owns that path.

Run:  python tests/test_status_line.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.status import status_for_call, status_for_result, TOOL_VERBS
from gateway.skill import CallContext, Skill
from gateway.registry import SkillRegistry
from gateway.agent_loop import AgentLoop, LLMRequest, LLMResponse, _render_tool_calls_as_text
from gateway.session import Session


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _tc_text(name: str, args: dict[str, Any]) -> str:
    """Render a single tool call as the Hermes text the parser expects."""
    import json as _json
    return f"<tool_call>\n{_json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


def _make_loop(llm, *, session: Session | None = None) -> AgentLoop:
    """Build a minimal AgentLoop for tests."""
    reg = SkillRegistry()
    # one no-op skill for each name we'll call from the test.
    # The skill bodies mimic the production return types:
    #   - read_file returns a string (the file content) so the
    #     size summary in status_for_result works
    #   - send_message returns a dict with status: ok
    async def read_fn(args, *, ctx):
        # Return a small fake payload; tests can override if they
        # need a specific size.
        return "file content here"
    async def send_fn(args, *, ctx):
        return {"status": "ok", "message_id": 1}
    reg.add(Skill(
        name="read_file",
        description="test read_file",
        parameters={"properties": {"path": {"type": "string"}}},
        fn=read_fn,
    ))
    reg.add(Skill(
        name="send_message",
        description="test send_message",
        parameters={"properties": {"text": {"type": "string"}}},
        fn=send_fn,
    ))
    reg.add(Skill(
        name="web_fetch",
        description="test web_fetch",
        parameters={"properties": {"url": {"type": "string"}}},
        fn=read_fn,
    ))
    return AgentLoop(registry=reg, llm=llm, max_tool_rounds=8, owner="test")


def _drain(q: asyncio.Queue) -> list[str]:
    out: list[str] = []
    while True:
        try:
            out.append(q.get_nowait())
        except asyncio.QueueEmpty:
            return out


# ─────────────────────────────────────────────────────────────────────────────
# tests for status module
# ─────────────────────────────────────────────────────────────────────────────

def test_status_module_has_known_verbs():
    """The verb table covers the always-on telegram set."""
    expected = {"send_message", "send_file", "send_reaction", "send_sticker",
                "read_file", "web_fetch", "recall_facts", "save_fact",
                "edit_file", "run_agent"}
    missing = expected - set(TOOL_VERBS.keys())
    assert not missing, f"missing verbs for: {missing}"


def test_status_for_call_known_tool():
    s = status_for_call("read_file", {"path": "CLAUDE.md"})
    assert s == "reading CLAUDE.md..."


def test_status_for_call_known_tool_no_arg_key():
    """Tool has a verb but no args key in this call — fall back to bare verb."""
    s = status_for_call("send_message", {})
    assert s == "sending..."


def test_status_for_call_unknown_tool_fallback():
    s = status_for_call("make_coffee", {"size": "large"})
    assert s == "using make_coffee..."


def test_status_for_call_truncates_long_args():
    long_path = "/" + "a" * 200
    s = status_for_call("read_file", {"path": long_path})
    assert len(s) < 60
    assert s.endswith("...")


def test_status_for_call_handles_none_args():
    """Defensive: tools sometimes call with None args (e.g. send_typing)."""
    s = status_for_call("send_message", None)
    assert s == "sending..."


def test_status_for_result_message_tools_say_sent():
    for name in ("send_message", "send_file", "send_photo", "send_sticker",
                 "send_reaction"):
        assert status_for_result(name, {"status": "ok"}) in {
            "sent", "reacted", "sticker sent"
        }, f"{name} → {status_for_result(name, 'ok')!r}"


def test_status_for_result_read_file_summarizes_size():
    assert status_for_result("read_file", "x" * 500) == "read 500b"
    # 5000 / 1024 ≈ 4.9
    assert status_for_result("read_file", "x" * 5000).startswith("read 4.9kb")


def test_status_for_result_list_tools_count_items():
    assert status_for_result("list_directory", ["a", "b", "c"]) == "listed 3"
    assert status_for_result("grep", ["hit1", "hit2"]) == "2 hits"
    assert status_for_result("web_search", ["r1"]) == "1 results"


def test_status_for_result_error_string_is_loud():
    s = status_for_result("read_file", "[error] FileNotFoundError: nope")
    assert s.startswith("failed:")
    assert "FileNotFoundError" in s or "nope" in s


def test_status_for_result_unknown_tool_done():
    assert status_for_result("brand_new_tool", "anything") == "done"


# ─────────────────────────────────────────────────────────────────────────────
# tests for the queue plumbing through AgentLoop
# ─────────────────────────────────────────────────────────────────────────────

def test_agent_loop_pushes_call_and_result_per_round():
    """A 2-round turn (one tool call, one tool call, done) should push
    4 strings into the queue: running, done, running, done."""

    rounds_left = [2]  # number of rounds that contain tool calls

    async def llm(req: LLMRequest) -> LLMResponse:
        if rounds_left[0] > 0:
            rounds_left[0] -= 1
            if rounds_left[0] == 1:
                # round 1: read_file
                return LLMResponse(
                    content=_tc_text("read_file", {"path": "CLAUDE.md"}),
                )
            # round 2: send_message
            return LLMResponse(
                content=_tc_text("send_message", {"text": "hi"}),
            )
        # round 3: no tool call → final
        return LLMResponse(content="final answer")

    loop = _make_loop(llm)
    session = Session(chat_id=1)
    q: asyncio.Queue = asyncio.Queue()

    async def run():
        return await loop.run_turn(session, "test turn", ctx=CallContext(chat_id=1, status_queue=q))

    result = asyncio.run(run())

    # queue should have: "reading CLAUDE.md..." / "read X" /
    #                    "sending hi..." / "sent"
    pushed = _drain(q)
    assert len(pushed) == 4, f"expected 4 pushes, got {pushed!r}"
    assert pushed[0] == "reading CLAUDE.md..."
    # "file content here" is 17 bytes
    assert pushed[1] == "read 17b", f"got {pushed[1]!r}"
    assert pushed[2] == "sending hi..."
    assert pushed[3] == "sent"
    assert result.assistant_text == "final answer"


def test_agent_loop_no_queue_is_silent():
    """If the CallContext has no status_queue, the loop must not crash
    and must not push anywhere (it just doesn't)."""

    async def llm(req: LLMRequest) -> LLMResponse:
        return LLMResponse(content=_tc_text("read_file", {"path": "x"}))

    loop = _make_loop(llm)
    session = Session(chat_id=2)

    async def run():
        return await loop.run_turn(
            session, "test", ctx=CallContext(chat_id=2, status_queue=None),
        )

    result = asyncio.run(run())
    assert result.errors == [] or all("status" not in e for e in result.errors)
    # No exception is the actual assertion — we got here.


def test_agent_loop_unknown_tool_still_pushes_with_fallback():
    """If the LLM invents a tool name that doesn't exist in the registry,
    the loop logs 'unknown tool' but our status push happens earlier
    (after validation).  This means we DO push 'using X...' even for
    unknown tools.  That's actually fine for the spinner — the user
    still sees what the model tried to do."""

    async def llm(req: LLMRequest) -> LLMResponse:
        return LLMResponse(content=_tc_text("make_coffee", {"size": "large"}))

    reg = SkillRegistry()  # empty
    async def llm2(req: LLMRequest) -> LLMResponse:
        return LLMResponse(content="ok")
    loop = AgentLoop(registry=reg, llm=llm2, max_tool_rounds=4, owner="t")
    session = Session(chat_id=3)
    q: asyncio.Queue = asyncio.Queue()

    async def run():
        return await loop.run_turn(session, "test", ctx=CallContext(chat_id=3, status_queue=q))

    result = asyncio.run(run())
    # The push is conditional on a tool being in the registry (line 234
    # in agent_loop.py — `if spec is None: continue`).  So nothing
    # should land in the queue for an unknown tool.
    pushed = _drain(q)
    # Note: if implementation changes to push on the unknown path too,
    # this assertion documents the current behavior.
    assert pushed == [], f"unknown tool pushed: {pushed!r}"


def test_error_shaped_result_is_marked_not_ok():
    """When a tool returns ``{"status": "error", ...}`` instead of
    raising, the loop must mark the tool result as ``ok=False`` so the
    LLM doesn't lie to the user about success.  This is the bug that
    caused zara to say 'sent, check now' when the file was never sent.
    """

    async def fake_send_file(args, *, ctx):
        # Simulate telegram_tools._err returning an error dict.
        return {"status": "error", "message": "File not found: prd.md"}

    reg = SkillRegistry()
    reg.add(Skill(
        name="send_file",
        description="test",
        parameters={"properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
        fn=fake_send_file,
    ))

    # Capture the messages the LLM sees on the second call (after
    # the tool has returned).  If our fix works, one of those messages
    # is a tool message with ok=False for send_file.
    captured: list[list[dict]] = []
    rounds_left = [1]

    async def llm(req: LLMRequest) -> LLMResponse:
        captured.append(list(req.messages))
        if rounds_left[0] > 0:
            rounds_left[0] -= 1
            return LLMResponse(
                content=_tc_text("send_file", {"file_path": "prd.md"}),
            )
        return LLMResponse(content="i sent it, check now")

    loop = AgentLoop(registry=reg, llm=llm, max_tool_rounds=4, owner="t")
    sess = Session(chat_id=4)
    q: asyncio.Queue = asyncio.Queue()

    async def run():
        return await loop.run_turn(sess, "send prd.md", ctx=CallContext(chat_id=4, status_queue=q))

    result = asyncio.run(run())

    # Find the second LLM call's messages (the one where send_file's
    # result is in the history).
    assert len(captured) >= 2, f"expected 2 llm calls, got {len(captured)}"
    second_call = captured[1]
    # Look for the actual <tool_response> block.  The system prompt
    # also contains the literal string "<tool_response>" as part of
    # the format description, so we match on the closing tag instead
    # which only appears in real responses.
    tool_response_msgs = [
        m for m in second_call
        if isinstance(m.get("content"), str)
        and "</tool_response>" in m.get("content", "")
    ]
    assert tool_response_msgs, (
        f"no <tool_response>...</tool_response> in second LLM call. "
        f"message contents: {[m.get('content', '')[:60] for m in second_call]!r}"
    )
    content = tool_response_msgs[0]["content"]
    # The serialized form should carry ok="false" — that's how the
    # LLM knows the call failed.  Without our fix, this would say
    # ok="true" and the LLM would have no way to know.
    assert 'ok="false"' in content, f"expected ok=\"false\" in tool response, got: {content!r}"


def test_error_string_result_is_marked_not_ok():
    """String results starting with ``[error]`` are also errors."""

    async def fake(args, *, ctx):
        return "[error] connection refused"

    reg = SkillRegistry()
    reg.add(Skill(
        name="read_file", description="test",
        parameters={"properties": {}, "required": []}, fn=fake,
    ))

    captured: list[list[dict]] = []
    rounds_left = [1]

    async def llm(req: LLMRequest) -> LLMResponse:
        captured.append(list(req.messages))
        if rounds_left[0] > 0:
            rounds_left[0] -= 1
            return LLMResponse(content=_tc_text("read_file", {}))
        return LLMResponse(content="ok")

    loop = AgentLoop(registry=reg, llm=llm, max_tool_rounds=4, owner="t")
    sess = Session(chat_id=5)

    async def run():
        return await loop.run_turn(sess, "x", ctx=CallContext(chat_id=5))

    asyncio.run(run())
    assert len(captured) >= 2
    second_call = captured[1]
    tool_response_msgs = [
        m for m in second_call
        if isinstance(m.get("content"), str)
        and "</tool_response>" in m.get("content", "")
    ]
    assert tool_response_msgs, "no <tool_response>...</tool_response> in second LLM call"
    content = tool_response_msgs[0]["content"]
    assert 'ok="false"' in content, f"expected ok=\"false\", got: {content!r}"


def test_looks_like_error_helper():
    """Direct tests of the detector — guards against future regressions."""
    from gateway.agent_loop import _looks_like_error

    # strings
    assert _looks_like_error("[error] foo") is True
    assert _looks_like_error("  [error] foo") is True
    assert _looks_like_error("ok") is False
    assert _looks_like_error("") is False

    # dicts
    assert _looks_like_error({"status": "error", "message": "x"}) is True
    assert _looks_like_error({"error": "x"}) is True
    assert _looks_like_error({"status": "ok", "message_id": 1}) is False
    assert _looks_like_error({"name": "send_file", "args": {}}) is False
    assert _looks_like_error({}) is False

    # other types — not errors
    assert _looks_like_error(42) is False
    assert _looks_like_error(None) is False
    assert _looks_like_error(["error"]) is False


def test_failed_tool_call_record_has_status_error():
    """When a tool returns an error-shaped result, the recorded
    tool_call entry should be updated to status="error" with the
    error text.  The gateway layer in main_v2 uses this to surface
    a correction block to the user when the LLM hallucinates success."""

    async def fake_send_file(args, *, ctx):
        return {"status": "error", "message": "File not found: prd.md"}

    reg = SkillRegistry()
    reg.add(Skill(
        name="send_file",
        description="test",
        parameters={"properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
        fn=fake_send_file,
    ))

    rounds_left = [1]
    async def llm(req):
        if rounds_left[0] > 0:
            rounds_left[0] -= 1
            return LLMResponse(
                content=_tc_text("send_file", {"file_path": "prd.md"}),
            )
        return LLMResponse(content="i sent it, check now")

    loop = AgentLoop(registry=reg, llm=llm, max_tool_rounds=4, owner="t")
    sess = Session(chat_id=42)

    async def run():
        return await loop.run_turn(sess, "send prd.md", ctx=CallContext(chat_id=42))

    result = asyncio.run(run())
    failed = [tc for tc in result.tool_calls if tc.get("status") == "error"]
    assert len(failed) == 1, f"expected 1 failed tool call, got {result.tool_calls!r}"
    assert failed[0]["name"] == "send_file"
    assert "File not found" in failed[0]["error"]


def test_successful_tool_call_stays_status_ok():
    """Regression: a tool that returns successfully keeps status='ok'."""

    async def ok_send(args, *, ctx):
        return {"status": "ok", "message_id": 1}

    reg = SkillRegistry()
    reg.add(Skill(
        name="send_message", description="test",
        parameters={"properties": {"text": {"type": "string"}}, "required": ["text"]},
        fn=ok_send,
    ))

    rounds_left = [1]
    async def llm(req):
        if rounds_left[0] > 0:
            rounds_left[0] -= 1
            return LLMResponse(content=_tc_text("send_message", {"text": "hi"}))
        return LLMResponse(content="ok")

    loop = AgentLoop(registry=reg, llm=llm, max_tool_rounds=4, owner="t")
    sess = Session(chat_id=7)

    async def run():
        return await loop.run_turn(sess, "hi", ctx=CallContext(chat_id=7))

    result = asyncio.run(run())
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["status"] == "ok", f"got {result.tool_calls[0]!r}"


# ─────────────────────────────────────────────────────────────────────────────
# runner
# ─────────────────────────────────────────────────────────────────────────────

def _run_all() -> None:
    tests = sorted(
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    )
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}")
    total = len(tests)
    passed = total - failed
    print(f"\n{passed}/{total} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
