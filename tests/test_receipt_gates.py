"""Tests for core.receipt_gates — inline Gates A + B. Spec §11 test plan."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import receipt_gates as G  # noqa: E402


def _tc(name, status="ok", result="", args=None):
    d = {"name": name, "args": args or {}, "status": status}
    if result is not None:
        d["result"] = result
    if status == "error":
        d["error"] = result
    return d


# ----------------------------- verifiable_intent --------------------------- #

def test_intent_weather():
    assert G.verifiable_intent("what's the weather in City") == ["weather"]

def test_intent_how_many_skills():
    assert G.verifiable_intent("how many skills do you have") == ["list_skills"]

def test_intent_news():
    assert G.verifiable_intent("any news today?") == ["news_api", "hn", "space_news"]

def test_intent_none_for_chat():
    assert G.verifiable_intent("hi") is None
    assert G.verifiable_intent("lol that's funny") is None
    assert G.verifiable_intent("what do you think about python") is None
    assert G.verifiable_intent("") is None


# ----------------------------- gate_a_triggers ----------------------------- #

def test_gate_a_triggers_on_verifiable_no_tools():
    assert G.gate_a_triggers("how many skills do you have", []) is True

def test_gate_a_off_when_tool_called():
    assert G.gate_a_triggers("how many skills do you have", [_tc("list_skills", result="229 skills")]) is False

def test_gate_a_off_for_chat():
    assert G.gate_a_triggers("hi", []) is False


# ----------------------------- extract_verifiable_claims ------------------- #

def test_extract_count():
    c = G.extract_verifiable_claims("you have 154 skills available")
    assert len(c) == 1 and c[0]["evidence"]["type"] == "count_from_tool"
    assert c[0]["evidence"]["equals"] == 154

def test_extract_temp():
    c = G.extract_verifiable_claims("it's 31° outside")
    assert len(c) == 1 and c[0]["evidence"]["type"] == "value_in_tool_result"

def test_extract_money():
    c = G.extract_verifiable_claims("that's $200 total")
    assert len(c) == 1

def test_extract_action():
    c = G.extract_verifiable_claims("I've sent the email to them")
    assert len(c) == 1 and c[0]["evidence"]["type"] == "tool_ok"
    assert "send_email" in c[0]["evidence"]["tools"]

def test_extract_negatives_extract_nothing():
    for txt in ["hi", "lol", "okay accha", "I think so", "nice one 😂",
                "that's a good idea", "hmm maybe", "I love that"]:
        assert G.extract_verifiable_claims(txt) == [], f"unexpected claims in {txt!r}"


# ----------------------------- match --------------------------------------- #

def test_match_count_supported():
    claim = {"evidence": {"type": "count_from_tool", "tool": "list_skills", "equals": 45}}
    assert G.match(claim, [_tc("list_skills", result="there are 45 skills")]) is True

def test_match_count_wrong_number_not_supported():
    claim = {"evidence": {"type": "count_from_tool", "tool": "list_skills", "equals": 154}}
    # result says 45, not 154 → unsupported
    assert G.match(claim, [_tc("list_skills", result="45 skills total")]) is False

def test_match_count_no_tool_call():
    claim = {"evidence": {"type": "count_from_tool", "tool": "list_skills", "equals": 154}}
    assert G.match(claim, []) is False

def test_match_value_numeric():
    claim = {"evidence": {"type": "value_in_tool_result", "tool": None, "value": "31", "numeric": True}}
    assert G.match(claim, [_tc("weather", result="temp 31.2 C")]) is True

def test_match_value_wrong_value():
    claim = {"evidence": {"type": "value_in_tool_result", "tool": None, "value": "31", "numeric": True}}
    assert G.match(claim, [_tc("weather", result="temp 28 C")]) is False

def test_match_value_error_receipt_ignored():
    claim = {"evidence": {"type": "value_in_tool_result", "tool": None, "value": "31", "numeric": True}}
    assert G.match(claim, [_tc("weather", status="error", result="boom")]) is False

def test_match_tool_ok_sent():
    claim = {"evidence": {"type": "tool_ok", "name": None, "verb": "sent",
                          "tools": ["send_email", "send_message"]}}
    assert G.match(claim, [_tc("send_email", result="Email sent successfully")]) is True

def test_match_tool_ok_no_send_tool():
    claim = {"evidence": {"type": "tool_ok", "name": None, "verb": "sent",
                          "tools": ["send_email", "send_message"]}}
    assert G.match(claim, [_tc("weather", result="31 C")]) is False

def test_match_git_commit_deferred():
    claim = {"evidence": {"type": "git_commit", "branch": "x"}}
    assert G.match(claim, [_tc("run_command", result="committed")]) is False

def test_match_unknown_type_never_verified():
    claim = {"evidence": {"type": "magic"}}
    assert G.match(claim, [_tc("x", result="y")]) is False


# ----------------------------- apply_inline_gate --------------------------- #

def test_apply_strips_unsupported_count_and_warns():
    reply, recs = G.apply_inline_gate(
        "how many skills do you have",
        "you have 154 skills ready to go!",
        [])  # no tool calls → unsupported
    assert "[?]" in reply and "154" not in reply
    assert "weren't backed" in reply
    assert len(recs) == 1 and recs[0]["matched"] is False

def test_apply_keeps_supported_count():
    reply, recs = G.apply_inline_gate(
        "how many skills do you have",
        "you have 45 skills ready",
        [_tc("list_skills", result="45 skills")])
    assert "45 skills" in reply and "[?]" not in reply
    assert recs == []

def test_apply_gate_a_hedge_for_prose_answer():
    # verifiable question, no tool, but NO extractable claim (prose)
    reply, recs = G.apply_inline_gate(
        "what's the weather like",
        "it's probably warm and sunny there",
        [])
    assert "without actually checking" in reply
    assert recs == []

def test_apply_non_verifiable_untouched():
    reply, recs = G.apply_inline_gate(
        "hi",
        "hey! what's up 😄",
        [])
    assert reply == "hey! what's up 😄"
    assert recs == []

def test_apply_strip_false_audit_mode():
    # audit mode: record the claim but don't redact/warn
    reply, recs = G.apply_inline_gate(
        "how many skills do you have",
        "you have 154 skills",
        [], strip=False)
    assert reply == "you have 154 skills"  # not redacted
    assert len(recs) == 1 and recs[0]["matched"] is False

def test_apply_action_claim_stripped_warns():
    reply, recs = G.apply_inline_gate(
        "did you send it",
        "I've sent the email to the recruiter",
        [])  # no send_email call
    # past-action isn't value-redacted but the warning fires
    assert "weren't backed" in reply
    assert len(recs) == 1

def test_apply_action_claim_supported_no_strip():
    reply, recs = G.apply_inline_gate(
        "did you send it",
        "I've sent the email to the recruiter",
        [_tc("send_email", result="Email sent successfully")])
    assert "weren't backed" not in reply
    assert recs == []


# ----------------------- gate_a_bounce_should_fire ------------------------- #
# Spec §4: the bounce only fires when she shipped a STRIP-WORTHY claim with
# no tool — not on every verifiable-intent zero-tool turn.

def test_bounce_fires_on_unsupported_count_claim():
    # "154 skills" with no list_skills call -> the fabrication case
    assert G.gate_a_bounce_should_fire(
        "how many skills do you have", "you have 154 skills", []) is True

def test_bounce_fires_on_unsupported_temp_claim():
    assert G.gate_a_bounce_should_fire(
        "what's the temperature", "it's 31° outside", []) is True

def test_bounce_off_for_past_action_not_intent():
    # past-action claims ("I've sent it") are NOT a verifiable-intent
    # turn (no allowlist intent matches) -> no bounce. Gate B strips them
    # independently; the bounce is only for world-questions a tool should
    # have answered (weather/skills/news/...).
    assert G.gate_a_bounce_should_fire(
        "did you send it", "I've sent the email", []) is False

def test_bounce_off_when_tool_was_called():
    # she DID call list_skills -> no bounce even if she states a count
    assert G.gate_a_bounce_should_fire(
        "how many skills do you have", "you have 229 skills",
        [_tc("list_skills", result="229 skills")]) is False

def test_bounce_off_when_no_verifiable_claim():
    # verifiable intent ("what is your name" matches wiki) but reply has no
    # strip-worthy claim -> no bounce (don't waste a re-run)
    assert G.gate_a_bounce_should_fire(
        "what is your name", "I'm Zara, your assistant", []) is False

def test_bounce_off_for_chat_turn():
    assert G.gate_a_bounce_should_fire(
        "hi", "hey babu!", []) is False

def test_bounce_off_when_intent_not_verifiable_but_claim_present():
    # no verifiable intent matched -> gate_a_triggers is False -> no bounce
    # (Gate B still handles the strip independently)
    assert G.gate_a_bounce_should_fire(
        "so what happened", "I fixed 3 bugs", []) is False
