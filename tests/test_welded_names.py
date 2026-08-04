"""tests/test_welded_names.py — tool names with the arguments welded on.

glm-5.2 emitted these live during a coder run (2026-08-05); each came back as
`unknown tool: ...`, wasting a verify round and helping exhaust the coder's
verify budget on a task it had actually completed correctly.

Distinct from the existing glm-5.2 case (whole call stringified into `name`,
which starts with '{'). Here the name starts VALID and then runs on.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protocol.parse import parse  # noqa: E402


def _one(payload: dict):
    r = parse("<tool_call>" + json.dumps(payload) + "</tool_call>")
    return r.calls[0] if r.calls else None


def test_newline_then_json_args():
    """'list_directory\\n{"path": "."}' — seen live."""
    c = _one({"name": 'list_directory\n{"path": "."}'})
    assert c is not None and c.name == "list_directory", c and c.name
    assert c.arguments == {"path": "."}, c.arguments


def test_truncated_kv_weld():
    """'read_file","path":"zz_test_duration.py' — seen live, unterminated."""
    c = _one({"name": 'read_file","path":"zz_test_duration.py'})
    assert c is not None and c.name == "read_file", c and c.name
    assert c.arguments == {"path": "zz_test_duration.py"}, c.arguments


def test_explicit_arguments_win_over_welded():
    """A real arguments field must never be overridden by salvaged junk."""
    c = _one({"name": 'web_x\n{"q": 1}', "arguments": {"q": 99}})
    assert c.name == "web_x"
    assert c.arguments == {"q": 99}, c.arguments


def test_clean_call_unchanged():
    c = _one({"name": "share_file", "arguments": {"file_path": "a.txt"}})
    assert c.name == "share_file" and c.arguments == {"file_path": "a.txt"}


def test_no_args_call_unchanged():
    c = _one({"name": "list_reminders"})
    assert c.name == "list_reminders" and c.arguments == {}


def test_quotes_inside_real_args_survive():
    c = _one({"name": "grep", "arguments": {"pattern": 'a"b'}})
    assert c.name == "grep" and c.arguments == {"pattern": 'a"b'}, c.arguments


def test_name_that_is_only_junk_is_left_alone():
    """No leading identifier -> don't invent one."""
    c = _one({"name": "!!!"})
    assert c is None or c.name == "!!!"


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
