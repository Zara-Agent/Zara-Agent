"""
tests/test_protocol.py — 28 tests for the protocol/ package.

Run from the project root:  python tests/test_protocol.py

No pytest dependency.  Each test is a function whose name starts with
"test_".  At the bottom, a small runner calls them all and reports.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

# Make `protocol` importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protocol import (
    SystemMessage, UserMessage, AssistantMessage, ToolMessage,
    messages_to_dicts, build_hermes_system_prompt,
    tool_to_block, tools_to_block, build_full_tools_section, spec_from_signature,
    ToolCall, ParseResult, parse, parse_single_block,
    serialize_tool_result, safe_content_for_log,
    ValidationError, ValidationResult, validate_call, error_reprompt_message,
)


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------

def test_messages_to_dicts_basic():
    msgs = [
        SystemMessage(content="you are zara"),
        UserMessage(content="hi"),
        AssistantMessage(content="hello!"),
    ]
    dicts = messages_to_dicts(msgs)
    assert len(dicts) == 3
    assert dicts[0]["role"] == "system"
    assert dicts[1]["role"] == "user"
    assert dicts[2]["role"] == "assistant"
    assert all("content" in d for d in dicts)


def test_messages_to_dicts_tool_message_keeps_id():
    msgs = [ToolMessage(content='{"ok":true}', name="send_message", tool_call_id="abc")]
    d = messages_to_dicts(msgs)[0]
    assert d["role"] == "tool"
    assert d["name"] == "send_message"
    assert d["tool_call_id"] == "abc"


def test_messages_to_dicts_assistant_with_tool_calls():
    msgs = [AssistantMessage(
        content="calling a tool",
        tool_calls=[{"name": "ping", "arguments": {}}],
    )]
    d = messages_to_dicts(msgs)[0]
    assert "tool_calls" in d
    assert d["tool_calls"][0]["name"] == "ping"


def test_build_hermes_system_prompt_includes_tools_and_owner():
    tools = tools_to_block([{
        "name": "ping",
        "description": "ping the host",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }])
    prompt = build_hermes_system_prompt(tools, extra="today is monday", owner="Owner")
    assert "Owner" in prompt
    assert "today is monday" in prompt
    assert "<tools>" in prompt
    assert "ping" in prompt
    assert "<tool_call>" in prompt  # tells the model the format


# ---------------------------------------------------------------------------
# tools_schema
# ---------------------------------------------------------------------------

def test_tool_to_block_single_line_json():
    spec = {"name": "f", "description": "d", "parameters": {"type": "object"}}
    block = tool_to_block(spec)
    # must not have newlines (one tool per line)
    assert "\n" not in block
    parsed = json.loads(block)
    assert parsed["name"] == "f"


def test_tools_to_block_empty():
    assert tools_to_block([]) == "<tools>\n</tools>"


def test_tools_to_block_two_tools():
    specs = [
        {"name": "a", "description": "A", "parameters": {"type": "object", "properties": {}, "required": []}},
        {"name": "b", "description": "B", "parameters": {"type": "object", "properties": {}, "required": []}},
    ]
    block = tools_to_block(specs)
    assert block.startswith("<tools>\n")
    assert block.endswith("\n</tools>")
    assert block.count('"name"') == 2
    assert "a" in block and "b" in block


def test_build_full_tools_section_matches_tools_to_block():
    specs = [{"name": "x", "description": "X", "parameters": {"type": "object", "properties": {}, "required": []}}]
    assert build_full_tools_section(specs) == tools_to_block(specs)


def test_spec_from_signature_simple_required():
    spec = spec_from_signature(
        "send",
        "Send a message.",
        "(chat_id: int, text: str)",
    )
    assert spec["name"] == "send"
    assert spec["description"] == "Send a message."
    params = spec["parameters"]
    assert params["type"] == "object"
    assert params["required"] == ["chat_id", "text"]
    assert params["properties"]["chat_id"]["type"] == "integer"
    assert params["properties"]["text"]["type"] == "string"


def test_spec_from_signature_optional_default_not_required():
    spec = spec_from_signature(
        "send",
        "Send.",
        "(chat_id: int, text: str, silent: bool = False)",
    )
    assert "silent" not in spec["parameters"]["required"]
    assert "chat_id" in spec["parameters"]["required"]
    assert spec["parameters"]["properties"]["silent"]["type"] == "boolean"


def test_spec_from_signature_strips_extra_parens():
    # Sometimes the signature is given as just the body, no parens
    spec = spec_from_signature(
        "send",
        "Send.",
        "target: str, text: str, count: int = 1",
    )
    assert "target" in spec["parameters"]["properties"]
    assert "count" not in spec["parameters"]["required"]  # has default


def test_spec_from_signature_adds_missing_close_paren():
    # Defensive: if the user forgets a close paren, we add it
    spec = spec_from_signature(
        "send",
        "Send.",
        "(target: str, text: str",
    )
    assert "target" in spec["parameters"]["properties"]
    assert "text" in spec["parameters"]["properties"]


def test_spec_from_signature_optional_union_nullable():
    # Optional[int] is Union[int, None] -> nullable
    spec = spec_from_signature(
        "f", "d", "(x: Optional[int])",
    )
    assert spec["parameters"]["properties"]["x"].get("nullable") is True


def test_spec_from_signature_list_arg():
    spec = spec_from_signature("f", "d", "(items: list[str])")
    items_schema = spec["parameters"]["properties"]["items"]
    assert items_schema["type"] == "array"
    assert items_schema["items"]["type"] == "string"


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------

def test_parse_hermes_single_call():
    raw = (
        'sure, calling the tool now\n'
        '<tool_call>\n'
        '{"name": "ping", "arguments": {"host": "localhost"}}\n'
        '</tool_call>'
    )
    r = parse(raw)
    assert len(r.calls) == 1
    assert r.calls[0].name == "ping"
    assert r.calls[0].arguments == {"host": "localhost"}
    assert r.calls[0].ok
    # The leading prose stays in unparsed
    assert "sure, calling" in r.unparsed


def test_parse_hermes_multiple_calls():
    raw = (
        '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "b", "arguments": {"y": 2}}\n</tool_call>'
    )
    r = parse(raw)
    assert len(r.calls) == 2
    assert r.calls[0].name == "a"
    assert r.calls[1].name == "b"


def test_parse_hermes_with_fence_inside():
    raw = (
        '<tool_call>\n```json\n'
        '{"name": "ping", "arguments": {"host": "x"}}\n'
        '```\n</tool_call>'
    )
    r = parse(raw)
    assert len(r.calls) == 1
    assert r.calls[0].name == "ping"


def test_parse_json_fence_format():
    raw = (
        'here you go:\n'
        '```json\n'
        '{"name": "send", "arguments": {"chat_id": 1, "text": "hi"}}\n'
        '```\n'
    )
    r = parse(raw)
    assert len(r.calls) == 1
    assert r.calls[0].name == "send"
    assert r.calls[0].arguments == {"chat_id": 1, "text": "hi"}


def test_parse_bare_json():
    raw = '{"name": "ping", "arguments": {}}'
    r = parse(raw)
    assert len(r.calls) == 1
    assert r.calls[0].name == "ping"


def test_parse_no_call_returns_empty():
    r = parse("just some prose, no calls here")
    assert r.calls == []
    assert r.unparsed == "just some prose, no calls here"


def test_parse_hermes_malformed_json_still_recovers():
    raw = (
        '<tool_call>\nnot valid json\n</tool_call>\n'
        '<tool_call>\n{"name": "good", "arguments": {}}\n</tool_call>'
    )
    r = parse(raw)
    # We accept the good one and skip the bad one
    good = [c for c in r.calls if c.ok]
    bad = [c for c in r.calls if not c.ok]
    assert len(good) == 1
    assert good[0].name == "good"
    assert len(bad) == 1
    assert "invalid JSON" in bad[0].error


def test_parse_hermes_missing_name_flagged():
    raw = '<tool_call>\n{"arguments": {"x": 1}}\n</tool_call>'
    r = parse(raw)
    assert len(r.calls) == 1
    assert r.calls[0].ok is False
    assert "name" in r.calls[0].error


def test_parse_single_block_returns_first():
    raw = (
        '<tool_call>\n{"name": "first", "arguments": {}}\n</tool_call>\n'
        '<tool_call>\n{"name": "second", "arguments": {}}\n</tool_call>'
    )
    c = parse_single_block(raw)
    assert c is not None
    assert c.name == "first"


# ---------------------------------------------------------------------------
# serialize
# ---------------------------------------------------------------------------

def test_serialize_tool_result_string():
    out = serialize_tool_result("ping", "pong", tool_call_id="abc")
    assert '<tool_response' in out
    assert 'tool_call_id="abc"' in out
    assert 'name="ping"' in out
    assert "pong" in out
    assert out.endswith("</tool_response>")


def test_serialize_tool_result_dict():
    out = serialize_tool_result("send", {"ok": True, "id": 42}, tool_call_id="x")
    assert '"ok": true' in out
    assert '"id": 42' in out


def test_serialize_tool_result_truncates_huge():
    huge = "x" * 100_000
    out = serialize_tool_result("dump", huge, tool_call_id="t")
    assert "truncated" in out
    assert len(out) < 100_000


def test_serialize_tool_result_error_prefix():
    out = serialize_tool_result("failing", "kaboom", tool_call_id="x", ok=False)
    assert 'ok="false"' in out
    assert "[error]" in out


def test_safe_content_for_log_truncates():
    s = safe_content_for_log("a" * 5000, max_chars=100)
    assert len(s) < 200
    assert "truncated" in s


# ---------------------------------------------------------------------------
# validator
# ---------------------------------------------------------------------------

def test_validate_call_ok():
    spec = {
        "name": "send",
        "parameters": {
            "type": "object",
            "properties": {
                "chat_id": {"type": "integer"},
                "text": {"type": "string"},
            },
            "required": ["chat_id", "text"],
        },
    }
    r = validate_call(spec, {"chat_id": 123, "text": "hi"})
    assert r.ok
    assert r.coerced_args == {"chat_id": 123, "text": "hi"}


def test_validate_call_string_coercion_to_int():
    spec = {
        "name": "send",
        "parameters": {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        },
    }
    r = validate_call(spec, {"count": "42"})
    assert r.ok
    assert r.coerced_args == {"count": 42}
    assert isinstance(r.coerced_args["count"], int)


def test_validate_call_string_coercion_to_bool():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {"flag": {"type": "boolean"}},
            "required": ["flag"],
        },
    }
    for s, expected in [("true", True), ("false", False), ("yes", True), ("0", False)]:
        r = validate_call(spec, {"flag": s})
        assert r.ok, f"failed for {s!r}"
        assert r.coerced_args["flag"] is expected


def test_validate_call_missing_required():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        },
    }
    r = validate_call(spec, {})
    assert not r.ok
    assert any("required" in e.message for e in r.errors)


def test_validate_call_wrong_type_no_coerce():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
    }
    r = validate_call(spec, {"a": [1, 2]}, coerce=False)
    assert not r.ok
    assert any("integer" in e.message for e in r.errors)


def test_validate_call_strict_rejects_extra():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": [],
        },
    }
    r = validate_call(spec, {"a": "x", "extra": "y"}, strict=True)
    assert not r.ok
    assert any("unknown field" in e.message for e in r.errors)


def test_validate_call_recursive_object():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {"age": {"type": "integer"}},
                    "required": ["age"],
                },
            },
            "required": ["user"],
        },
    }
    r = validate_call(spec, {"user": {"age": "30"}})  # string coerced
    assert r.ok
    assert r.coerced_args["user"]["age"] == 30


def test_validate_call_recursive_array():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["ids"],
        },
    }
    r = validate_call(spec, {"ids": ["1", "2", "3"]})
    assert r.ok
    assert r.coerced_args["ids"] == [1, 2, 3]


def test_validate_call_enum():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b", "c"]},
            },
            "required": ["mode"],
        },
    }
    assert validate_call(spec, {"mode": "a"}).ok
    bad = validate_call(spec, {"mode": "z"})
    assert not bad.ok
    assert any("enum" in e.message for e in bad.errors)


def test_validate_call_args_not_object():
    r = validate_call({"parameters": {}}, ["not", "a", "dict"])
    assert not r.ok
    assert "object" in r.errors[0].message


def test_error_reprompt_message_format():
    spec = {
        "name": "f",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
    }
    r = validate_call(spec, {"a": "not-a-number"}, coerce=False)
    msg = error_reprompt_message(r)
    assert "error" in msg.lower()
    assert "arguments.a" in msg
    assert msg == "" if r.ok else len(msg) > 0


# ---------------------------------------------------------------------------
# Stage A: multi-format tool-call parsing
# ---------------------------------------------------------------------------

def test_parse_openai_arguments_as_json_string():
    """OpenAI native: arguments is a JSON *string*, not an object."""
    raw = '<tool_call>{"name": "send_file", "arguments": "{\\"file_path\\": \\"a.py\\"}"}</tool_call>'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].ok
    assert r.calls[0].name == "send_file"
    assert r.calls[0].arguments == {"file_path": "a.py"}


def test_parse_openai_function_wrapper():
    """OpenAI shape: {"type":"function","function":{"name","arguments"}}."""
    raw = '{"type": "function", "function": {"name": "grep", "arguments": {"pattern": "foo"}}}'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].ok
    assert r.calls[0].name == "grep"
    assert r.calls[0].arguments == {"pattern": "foo"}


def test_parse_parameters_alias():
    """`parameters` is accepted as an alias for `arguments` (was a latent bug)."""
    raw = '<tool_call>{"name": "read_file", "parameters": {"path": "x"}}</tool_call>'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].ok
    assert r.calls[0].arguments == {"path": "x"}


def test_parse_llama_python_tag():
    """Llama 3.x: <|python_tag|>{...}<|eom_id|>."""
    raw = '<|python_tag|>{"name": "web_fetch", "arguments": {"url": "http://x"}}<|eom_id|>'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].ok
    assert r.calls[0].name == "web_fetch"
    assert r.calls[0].arguments == {"url": "http://x"}


def test_parse_function_xml():
    """Qwen/Llama <function=name>{json}</function>."""
    raw = '<function=send_message>{"text": "hi"}</function>'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].ok
    assert r.calls[0].name == "send_message"
    assert r.calls[0].arguments == {"text": "hi"}


def test_parse_tool_calls_envelope_array():
    """{"tool_calls": [ {...}, {...} ]} yields multiple calls."""
    raw = ('{"tool_calls": ['
           '{"name": "a", "arguments": {"x": 1}}, '
           '{"name": "b", "arguments": {"y": 2}}]}')
    r = parse(raw)
    assert len(r.calls) == 2
    assert [c.name for c in r.calls] == ["a", "b"]
    assert r.calls[1].arguments == {"y": 2}


def test_parse_bare_json_array_of_calls():
    raw = '[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]'
    r = parse(raw)
    assert [c.name for c in r.calls] == ["a", "b"]


def test_parse_still_handles_canonical_hermes():
    """Regression: the canonical single Hermes call still works."""
    raw = '<tool_call>{"name": "x", "arguments": {"a": 1}}</tool_call>'
    r = parse(raw)
    assert len(r.calls) == 1 and r.calls[0].name == "x"
    assert r.calls[0].arguments == {"a": 1}


def test_parse_prose_is_not_a_call():
    """Plain text with no call shape yields zero calls (no false positives)."""
    r = parse("Sure, I'll help you with that — what file did you mean?")
    assert r.calls == []


def test_parse_data_json_without_name_is_not_a_call():
    """A JSON object that isn't a tool call (no name key) is left alone."""
    r = parse('{"temperature": 21, "humidity": 80}')
    assert r.calls == []


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all() -> tuple[int, int, list[tuple[str, str]]]:
    failures: list[tuple[str, str]] = []
    passed = 0
    total = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        total += 1
        try:
            fn()
            passed += 1
        except Exception:
            tb = traceback.format_exc()
            failures.append((name, tb))
    return passed, total, failures


if __name__ == "__main__":
    passed, total, failures = _run_all()
    print(f"\n{passed}/{total} tests passed")
    for name, tb in failures:
        print(f"\n--- FAIL: {name} ---\n{tb}")
    sys.exit(1 if failures else 0)
