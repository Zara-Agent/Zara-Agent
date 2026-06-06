"""
tests/test_recall_skill.py — tests for the recall_markdown skill.

Run:  python tests/test_recall_skill.py

Covers:
  - skill is registered on the gateway
  - skill returns the prompt block for a matching query
  - skill returns "(no matches)" for a non-matching query
  - skill returns "(no query)" when query is empty
  - skill returns "(memory store not attached...)" when no store
  - skill respects the limit kwarg
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.gateway import Gateway, GatewayConfig
from gateway.skill import CallContext
from gateway.session import Session
from memory_layer.store import Store


def _fake_llm(req):
    """A no-op LLM that never gets called in these tests."""
    raise RuntimeError("llm should not be called")


def _seeded_store() -> Store:
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="recall_skill_")))
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "let's talk about the migration to sqlite next week")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user",
                  "remind me about the coffee shop meeting with sam")
    return s


def _build_gateway(store):
    cfg = GatewayConfig(
        ollama_url="http://0.0.0.0:0",  # no ollama; recall falls back
    )
    gw = Gateway(cfg, _fake_llm, memory_store=store)
    return gw


def test_skill_is_registered():
    gw = _build_gateway(_seeded_store())
    skill = gw.registry.get("recall_markdown")
    assert skill is not None
    assert "memory" in skill.tags
    assert "long-tail" in skill.tags


def test_recall_skill_returns_block():
    s = _seeded_store()
    gw = _build_gateway(s)
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    out = asyncio_run(skill.call({"query": "sqlite migration"}, ctx=ctx))
    # format
    assert "## Relevant past conversations" in out
    assert "migration" in out.lower() or "sqlite" in out.lower()


def test_recall_skill_handles_no_match():
    s = _seeded_store()
    gw = _build_gateway(s)
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    out = asyncio_run(skill.call({"query": "zulu xray alpha"}, ctx=ctx))
    assert out == "(no matches)"


def test_recall_skill_handles_empty_query():
    s = _seeded_store()
    gw = _build_gateway(s)
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    out = asyncio_run(skill.call({"query": ""}, ctx=ctx))
    assert out == "(no query)"
    out = asyncio_run(skill.call({}, ctx=ctx))
    assert out == "(no query)"


def test_recall_skill_handles_no_store():
    cfg = GatewayConfig(ollama_url="http://0.0.0.0:0")
    gw = Gateway(cfg, _fake_llm)  # no memory_store
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    out = asyncio_run(skill.call({"query": "anything"}, ctx=ctx))
    assert "memory store not attached" in out


def test_recall_skill_respects_limit():
    s = _seeded_store()
    # add a few more turns so we can actually test limiting
    s.append_turn("2026-06-06", "2026-06-06T09:00:00", "user",
                  "sqlite is the plan for sure")
    s.append_turn("2026-06-06", "2026-06-06T10:00:00", "assistant",
                  "agreed, migration is on track")
    s.append_turn("2026-06-07", "2026-06-07T10:00:00", "user",
                  "sqlite migration: when?")
    gw = _build_gateway(s)
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    out = asyncio_run(skill.call({"query": "sqlite migration", "limit": 1}, ctx=ctx))
    # the block has at most one entry
    assert "## Relevant past conversations" in out
    # count the "- " lines
    lines = [l for l in out.splitlines() if l.startswith("- ")]
    assert len(lines) == 1


def test_recall_skill_clamps_huge_limit():
    s = _seeded_store()
    gw = _build_gateway(s)
    ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
    skill = gw.registry.get("recall_markdown")
    # limit=999 should be clamped to 20 (no error)
    out = asyncio_run(skill.call({"query": "sqlite", "limit": 999}, ctx=ctx))
    assert "## Relevant past conversations" in out or out == "(no matches)"


def asyncio_run(coro):
    import asyncio
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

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
