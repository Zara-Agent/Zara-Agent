#!/usr/bin/env python3
"""Flat tool-call shapes, from real nemotron output on 2026-08-16.

The danger is over-parsing: this runs last, but if it were loose it would
turn ordinary replies into tool calls. Most tests below pin what must NOT
parse.
"""
import pytest
from protocol.parse import parse


def names(t):
    return [c.name for c in parse(t).calls]


# --- must parse (real observed output) ------------------------------------

def test_name_newline_json():
    r = parse('list_skills\n{\n  "verbose": true\n}')
    assert [c.name for c in r.calls] == ["list_skills"]
    assert r.calls[0].arguments == {"verbose": True}


def test_name_immediately_followed_by_json():
    r = parse('read_file{"path": "CLAUDE.md"}')
    assert r.calls[0].name == "read_file"
    assert r.calls[0].arguments == {"path": "CLAUDE.md"}


def test_name_space_json():
    r = parse('list_directory {"path": "/home/user"}')
    assert r.calls[0].name == "list_directory"


def test_bare_snake_case_name_is_an_argumentless_call():
    r = parse("list_skills")
    assert [c.name for c in r.calls] == ["list_skills"]
    assert r.calls[0].arguments == {}


def test_trailing_prose_after_json_is_tolerated():
    r = parse('read_file{"path": "a.txt"} then I will summarise it')
    assert r.calls[0].name == "read_file"


# --- must NOT parse -------------------------------------------------------

@pytest.mark.parametrize("t", [
    "haan babu, sab thik hai",
    "ok",
    "yes",
    "154 skills total. 59 always on, 95 long tail.",
    "hey baby hows your day going",
    "main theek hoon, tum kaise ho?",
    "nahi ho paya — wo file nahi mili",
])
def test_ordinary_replies_are_not_calls(t):
    assert names(t) == [], f"over-parsed: {t!r}"


def test_single_plain_word_is_not_a_call():
    """No underscore -> not a tool name. 'ok'/'haan' must stay text."""
    assert names("haan") == []
    assert names("done") == []


# --- must not shadow the real formats -------------------------------------

def test_hermes_still_wins():
    r = parse('<tool_call>{"name": "web_search", "arguments": {"q": "pi"}}</tool_call>')
    assert [c.name for c in r.calls] == ["web_search"]


def test_bare_json_envelope_still_wins():
    r = parse('{"name": "read_file", "arguments": {"path": "x"}}')
    assert [c.name for c in r.calls] == ["read_file"]
