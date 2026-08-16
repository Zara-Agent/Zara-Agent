#!/usr/bin/env python3
"""Anthropic <-> OpenAI translation.

The tool round-trip is what matters: Claude Code's whole loop is
tool_use -> tool_result -> next tool_use, and each direction crosses a
different shape in the two APIs.
"""
import json
import pytest

import anthropic_shim as S


# --- request: Anthropic -> OpenAI -----------------------------------------

def test_system_becomes_a_system_message():
    p = S.to_openai({"system": "be terse",
                     "messages": [{"role": "user", "content": "hi"}]})
    assert p["messages"][0] == {"role": "system", "content": "be terse"}
    assert p["messages"][1] == {"role": "user", "content": "hi"}


def test_system_as_blocks():
    p = S.to_openai({"system": [{"type": "text", "text": "rule one"}],
                     "messages": []})
    assert p["messages"][0]["content"] == "rule one"


def test_text_blocks_flatten():
    p = S.to_openai({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    assert p["messages"][0]["content"] == "a\nb"


def test_tools_schema_is_renamed():
    p = S.to_openai({"messages": [], "tools": [
        {"name": "read_file", "description": "read",
         "input_schema": {"type": "object",
                          "properties": {"path": {"type": "string"}}}}]})
    fn = p["tools"][0]["function"]
    assert p["tools"][0]["type"] == "function"
    assert fn["name"] == "read_file"
    assert fn["parameters"]["properties"]["path"]["type"] == "string"


def test_assistant_tool_use_becomes_tool_calls():
    p = S.to_openai({"messages": [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "read_file",
         "input": {"path": "/x"}}]}]})
    m = p["messages"][0]
    assert m["role"] == "assistant"
    tc = m["tool_calls"][0]
    assert tc["id"] == "toolu_1"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "/x"}


def test_tool_result_becomes_role_tool():
    """Anthropic returns results inside a USER message; OpenAI needs a
    separate role=tool keyed by call id. Getting this wrong breaks the loop
    after the first tool call."""
    p = S.to_openai({"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1",
         "content": "file contents"}]}]})
    assert p["messages"][0] == {"role": "tool", "tool_call_id": "toolu_1",
                                "content": "file contents"}


def test_tool_choice_variants():
    mk = lambda tc: S.to_openai({"messages": [], "tool_choice": tc})
    assert mk({"type": "auto"})["tool_choice"] == "auto"
    assert mk({"type": "any"})["tool_choice"] == "required"
    assert mk({"type": "tool", "name": "edit_file"})["tool_choice"] == {
        "type": "function", "function": {"name": "edit_file"}}


def test_max_tokens_defaults_and_passthrough():
    assert S.to_openai({"messages": []})["max_tokens"] == 4096
    assert S.to_openai({"messages": [], "max_tokens": 99})["max_tokens"] == 99


# --- response: OpenAI -> Anthropic ----------------------------------------

def test_text_response():
    out = S.to_anthropic({
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}}, "m")
    assert out["content"] == [{"type": "text", "text": "hello"}]
    assert out["stop_reason"] == "end_turn"
    assert out["usage"] == {"input_tokens": 5, "output_tokens": 2}
    assert out["role"] == "assistant" and out["type"] == "message"


def test_tool_call_response_becomes_tool_use():
    out = S.to_anthropic({"choices": [{"message": {"content": None,
        "tool_calls": [{"id": "call_1", "function": {
            "name": "edit_file",
            "arguments": '{"path": "/x", "old": "a", "new": "b"}'}}]},
        "finish_reason": "tool_calls"}]}, "m")
    blk = out["content"][0]
    assert blk["type"] == "tool_use"
    assert blk["name"] == "edit_file"
    assert blk["input"]["old"] == "a"
    assert out["stop_reason"] == "tool_use"


def test_malformed_tool_arguments_do_not_crash():
    out = S.to_anthropic({"choices": [{"message": {"tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": "not json"}}]},
        "finish_reason": "tool_calls"}]}, "m")
    assert out["content"][0]["input"] == {"_raw": "not json"}


def test_empty_response_still_valid():
    """Anthropic clients reject an empty content array."""
    out = S.to_anthropic({"choices": [{"message": {}, "finish_reason": "stop"}]}, "m")
    assert out["content"] == [{"type": "text", "text": ""}]


def test_length_maps_to_max_tokens():
    out = S.to_anthropic({"choices": [{"message": {"content": "x"},
                                       "finish_reason": "length"}]}, "m")
    assert out["stop_reason"] == "max_tokens"


# --- full round trip -------------------------------------------------------

def test_tool_loop_round_trip():
    """assistant tool_use -> user tool_result -> next request stays coherent."""
    convo = {"messages": [
        {"role": "user", "content": "fix /tmp/x.py"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_9", "name": "read_file",
             "input": {"path": "/tmp/x.py"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_9",
             "content": "def f(): retrun 1"}]},
    ]}
    p = S.to_openai(convo)
    roles = [m["role"] for m in p["messages"]]
    assert roles == ["user", "assistant", "tool"]
    assert p["messages"][2]["tool_call_id"] == "toolu_9"
    assert p["messages"][1]["tool_calls"][0]["id"] == "toolu_9"
