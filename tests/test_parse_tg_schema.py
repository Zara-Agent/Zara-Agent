"""Tests for parse_tg_tool_schema."""

import sys
sys.path.insert(0, ".")

from tools.parse_tg_tool_schema import parse_params_block, to_json_schema, extract_schema_from_description


def test_single_required_string():
    r = parse_params_block("params: path (str)")
    assert r == [{"name": "path", "optional": False, "type_schema": {"type": "string"}}]


def test_optional_int():
    r = parse_params_block("params: path (str), start_line? (int)")
    assert r[0]["name"] == "path"
    assert r[0]["optional"] is False
    assert r[1]["name"] == "start_line"
    assert r[1]["optional"] is True
    assert r[1]["type_schema"] == {"type": "integer"}


def test_union_type_with_null():
    r = parse_params_block("params: target (str|None)")
    assert r[0]["type_schema"]["anyOf"] == [{"type": "string"}, {"type": "null"}]


def test_quoted_literal_enum():
    r = parse_params_block("params: parse_mode? ('md'|'html'|None)")
    s = r[0]["type_schema"]
    assert s["type"] == "string"
    assert "md" in s["enum"]
    assert "html" in s["enum"]
    assert None in s["enum"]


def test_username_or_id_union():
    r = parse_params_block("params: target (username|id), text")
    s = r[0]["type_schema"]
    assert "anyOf" in s
    assert s == {"anyOf": [{"type": "string"}, {"type": "string"}]}


def test_multiline_params():
    desc = """
Do something useful.
params: target (username|id), text, reply_to? (msg_id), silent? (bool),
        schedule_ts? (unix epoch int), parse_mode? ('md'|'html'|None)
"""
    r = parse_params_block(desc)
    assert r is not None
    names = [p["name"] for p in r]
    assert names == ["target", "text", "reply_to", "silent", "schedule_ts", "parse_mode"]
    optional = [p["optional"] for p in r]
    assert optional == [False, False, True, True, True, True]


def test_to_json_schema():
    params = parse_params_block("params: url (str), max_results? (int)")
    schema = to_json_schema(params)
    assert schema["type"] == "object"
    assert "url" in schema["properties"]
    assert "max_results" in schema["properties"]
    assert schema["required"] == ["url"]


def test_to_json_schema_empty():
    s = to_json_schema(None)
    assert s == {"type": "object", "properties": {}, "required": []}


def test_extract_from_description():
    desc = """
Read a local file.
params: path (str), start_line? (int), end_line? (int)
"""
    s = extract_schema_from_description(desc)
    assert s["required"] == ["path"]
    assert "start_line" in s["properties"]
    assert "end_line" in s["properties"]


def test_no_params_block():
    s = extract_schema_from_description("Some tool that takes no parameters.")
    assert s == {"type": "object", "properties": {}, "required": []}


if __name__ == "__main__":
    test_single_required_string()
    test_optional_int()
    test_union_type_with_null()
    test_quoted_literal_enum()
    test_username_or_id_union()
    test_multiline_params()
    test_to_json_schema()
    test_to_json_schema_empty()
    test_extract_from_description()
    test_no_params_block()
    print("10/10 tests passed")
