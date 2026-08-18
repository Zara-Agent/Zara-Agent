"""tests/test_mcp_client.py — Zara can hold other people's tools.

She has served MCP since the start but could never consume it: she could BE
a tool, not use one. This was the last real borrow from Hermes in the
2026-07-25 gap analysis. Tested against an actual MCP server over stdio,
not a mock — the point is the protocol working, and a mock would prove the
mock.
"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import mcp_client as M  # noqa: E402
from gateway.skill import Skill  # noqa: E402

SERVER = Path(__file__).resolve().parent / "fixtures" / "mcp_demo_server.py"
PY = sys.executable


def _spec():
    return {"demo": {"command": PY, "args": [str(SERVER)]}}


def _run(coro):
    return asyncio.run(coro)


# ── config ─────────────────────────────────────────────────────────────────

def test_missing_config_is_not_an_error():
    """No config means no servers and no cost — not a crash at startup."""
    assert M.load_config(Path("/nope/none.json")) == {}


def test_broken_config_does_not_raise():
    p = Path(tempfile.mkdtemp()) / "mcp_servers.json"
    p.write_text("{not json", encoding="utf-8")
    assert M.load_config(p) == {}


def test_names_are_namespaced():
    """A third-party tool must not shadow one of Zara's 230."""
    assert M.skill_name("filesystem", "read_file") == "mcp__filesystem__read_file"
    assert "/" not in M.skill_name("a/b", "c d")


def test_kill_switch():
    old = os.environ.get("ZARA_MCP_CLIENT")
    try:
        os.environ["ZARA_MCP_CLIENT"] = "0"
        assert M.enabled() is False
        os.environ["ZARA_MCP_CLIENT"] = "1"
        assert M.enabled() is True
    finally:
        if old is None:
            os.environ.pop("ZARA_MCP_CLIENT", None)
        else:
            os.environ["ZARA_MCP_CLIENT"] = old


# ── the real protocol ──────────────────────────────────────────────────────

def test_connects_and_discovers_tools():
    async def go():
        c = M.MCPClient()
        try:
            await c.connect_all(_spec())
            names = sorted(t.name for t in c.tools.get("demo", []))
            assert names == ["add", "always_fails"], names
            assert not c.errors, c.errors
        finally:
            await c.close()
    _run(go())


def test_calls_a_tool_and_gets_its_result():
    async def go():
        c = M.MCPClient()
        try:
            await c.connect_all(_spec())
            out = await c.call("demo", "add", {"a": 2, "b": 3})
            assert "sum=5" in out, out
        finally:
            await c.close()
    _run(go())


def test_a_failing_tool_reports_the_failure():
    """It must not come back looking like an empty success — that is the
    failure shape this codebase keeps hitting."""
    async def go():
        c = M.MCPClient()
        try:
            await c.connect_all(_spec())
            out = await c.call("demo", "always_fails", {"reason": "boom"})
            assert out.startswith("❌"), out
            assert "boom" in out
        finally:
            await c.close()
    _run(go())


def test_unknown_server_is_reported_not_raised():
    async def go():
        c = M.MCPClient()
        out = await c.call("nope", "add", {})
        assert out.startswith("❌") and "not connected" in out
    _run(go())


def test_one_bad_server_does_not_stop_the_others():
    async def go():
        c = M.MCPClient()
        spec = dict(_spec())
        spec["broken"] = {"command": "/definitely/not/a/binary", "args": []}
        try:
            await c.connect_all(spec)
            assert "demo" in c.sessions
            assert "broken" in c.errors
        finally:
            await c.close()
    _run(go())


# ── becoming skills ────────────────────────────────────────────────────────

def test_tools_become_registrable_skills():
    async def go():
        c = M.MCPClient()
        try:
            await c.connect_all(_spec())
            skills = c.build_skills(Skill)
            by = {s.name: s for s in skills}
            add = by["mcp__demo__add"]
            assert add.category == "mcp"
            # long-tail: her system prompt is already ~21k tokens
            assert add.always_on is False
            assert "MCP" in add.description
            assert "a" in add.parameters["properties"]
            return await add.fn({"a": 7, "b": 1}, ctx=None)
        finally:
            await c.close()
    assert "sum=8" in _run(go())


def test_text_flattening_names_non_text_blocks():
    """A dropped image block would read as an empty success."""
    class B:
        type = "image"
        text = None
    class R:
        content = [B()]
        isError = False
    assert "[image]" in M._text_of(R())


def test_empty_result_is_explicit():
    class R:
        content = []
        isError = False
    assert "no content" in M._text_of(R())


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
