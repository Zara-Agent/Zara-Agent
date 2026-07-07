"""Deterministic tool-calling reliability: the loop must feed a corrective
reprompt back to the model when it emits an unknown tool name or a malformed
<tool_call> block — so gemma4:31b can self-correct instead of re-hallucinating
the same broken call every round until max_tool_rounds.

Run: ./.venv/bin/python -m pytest tests/test_tool_reliability.py -q
 or: ./.venv/bin/python tests/test_tool_reliability.py
"""
from __future__ import annotations

import asyncio

from gateway import Skill, SkillRegistry, Session, AgentLoop, LLMResponse


def _capturing_mock(responses):
    """Mock LLM that records the messages it was called with each round."""
    seen = []
    q = list(responses)
    i = {"n": 0}

    async def call(req):
        seen.append(req.messages)
        r = q[i["n"]] if i["n"] < len(q) else LLMResponse(content="(no more)")
        i["n"] += 1
        return r
    return call, seen


def _mk_registry():
    reg = SkillRegistry()
    def send_message(args, *, ctx):
        return f"SENT:{args.get('text')}"
    reg.add(Skill(
        "send_message", "send a telegram message",
        {"properties": {"text": {"type": "string"}}, "required": ["text"]},
        send_message, always_on=True,
    ))
    return reg


def test_unknown_tool_reprompts_with_did_you_mean():
    """Typo'd tool name -> loop injects a 'did you mean send_message' reprompt,
    model retries with the correct name, call succeeds."""
    reg = _mk_registry()
    call, seen = _capturing_mock([
        # round 1: misspelled tool
        LLMResponse(content='<tool_call>\n{"name": "send_mesage", "arguments": {"text": "hi"}}\n</tool_call>'),
        # round 2: model corrects after the reprompt
        LLMResponse(content='<tool_call>\n{"name": "send_message", "arguments": {"text": "hi"}}\n</tool_call>'),
        # round 3: final answer
        LLMResponse(content="sent it"),
    ])
    loop = AgentLoop(reg, call, model="test", max_tool_rounds=6)
    result = asyncio.run(loop.run_turn(Session(chat_id=1), "message owner"))

    # 1) The corrective reprompt actually reached the model on round 2.
    round2_msgs = seen[1]
    joined = " ".join(m.get("content", "") for m in round2_msgs)
    assert "send_mesage" in joined, "reprompt should name the bad tool"
    assert "no tool named" in joined.lower()
    assert "send_message" in joined, "did-you-mean should suggest the real tool"

    # 2) The turn recovered: the corrected call ran and succeeded.
    statuses = [tc.get("status") for tc in result.tool_calls]
    assert "unknown_tool" in statuses, f"expected an unknown_tool record, got {statuses}"
    assert "ok" in statuses, f"expected a recovered ok call, got {statuses}"
    assert result.assistant_text == "sent it"
    print("PASS unknown_tool reprompt+recovery; statuses=", statuses)


def test_malformed_tool_call_reprompts():
    """A <tool_call> block with invalid JSON -> loop injects a 'could not be
    parsed' reprompt so the model re-emits valid JSON."""
    reg = _mk_registry()
    call, seen = _capturing_mock([
        # round 1: broken JSON (missing quote / brace)
        LLMResponse(content='<tool_call>\n{"name": "send_message", "arguments": {text: hi}\n</tool_call>'),
        # round 2: fixed
        LLMResponse(content='<tool_call>\n{"name": "send_message", "arguments": {"text": "hi"}}\n</tool_call>'),
        LLMResponse(content="done"),
    ])
    loop = AgentLoop(reg, call, model="test", max_tool_rounds=6)
    result = asyncio.run(loop.run_turn(Session(chat_id=2), "send"))

    round2_msgs = seen[1]
    joined = " ".join(m.get("content", "") for m in round2_msgs).lower()
    assert "could not be parsed" in joined, "malformed reprompt should reach the model"
    statuses = [tc.get("status") for tc in result.tool_calls]
    assert "ok" in statuses, f"expected recovery, got {statuses}"
    print("PASS malformed reprompt+recovery; statuses=", statuses)


def test_unknown_tool_no_close_match_still_reprompts():
    """No near match -> generic reprompt, still fed back (no silent stall)."""
    reg = _mk_registry()
    call, seen = _capturing_mock([
        LLMResponse(content='<tool_call>\n{"name": "zzqqxx", "arguments": {}}\n</tool_call>'),
        LLMResponse(content="giving up"),
    ])
    loop = AgentLoop(reg, call, model="test", max_tool_rounds=6)
    result = asyncio.run(loop.run_turn(Session(chat_id=3), "x"))
    joined = " ".join(m.get("content", "") for m in seen[1]).lower()
    assert "no tool named" in joined
    assert any("unknown tool" in e for e in result.errors)
    print("PASS no-close-match reprompt")


if __name__ == "__main__":
    test_unknown_tool_reprompts_with_did_you_mean()
    test_malformed_tool_call_reprompts()
    test_unknown_tool_no_close_match_still_reprompts()
    print("\nALL PASS")
