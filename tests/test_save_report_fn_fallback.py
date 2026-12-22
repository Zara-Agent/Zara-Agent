"""Test save_report_fn fallback to save_to_inbox (Notion) via gateway skill registry."""
from __future__ import annotations

import sys
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.skill import Skill, CallContext


async def _test_save_report_fn_fallback():
    """Test that save_report_fn falls back to save_to_inbox when vault save is refused."""
    from gateway.gateway import Gateway
    from gateway.gateway import GatewayConfig
    import tempfile

    # Create a minimal gateway
    tmp = Path(tempfile.mkdtemp())
    config = GatewayConfig(
        model="test",
        temperature=0.7,
        num_ctx=4096,
        max_tool_rounds=5,
        owner="test",
        data_dir=tmp,
    )

    # Mock the LLM to avoid needing Ollama
    mock_llm = AsyncMock()
    mock_llm.return_value = MagicMock(content="test response")

    gw = Gateway(config, llm=mock_llm)

    # Register a mock save_to_inbox skill
    async def mock_save_to_inbox(args, *, ctx):
        return f"saved to Notion: {args['title']}"

    save_to_inbox_skill = Skill(
        name="save_to_inbox",
        description="Save to Notion",
        parameters={"type": "object", "properties": {"title": {"type": "string"}, "content": {"type": "string"}}, "required": ["title"]},
        fn=mock_save_to_inbox,
    )
    gw.registry.add(save_to_inbox_skill)

    # Create a mock session
    session = MagicMock()
    session.tool_allowlist = frozenset()
    session.system_extras = {}

    ctx = CallContext(gateway=gw, session=session, chat_id=12345)

    # Test 1: Refused report should trigger fallback
    from gateway.gateway import _builtin_skills
    import core.autonomy as autonomy

    # We need to test save_report_fn directly
    args = {"title": "Test Report", "body": "Some content that will be refused, long enough to pass the pre-save length check."}
    extras = {
        "tool_allowlist": frozenset(),
        "tools_ok": False,  # This will cause refusal
    }
    ctx.extras = extras

    # Patch save_report to return a refusal
    with patch("core.autonomy.save_report", return_value="[refused] no tool returned anything"):
        result = await gw.registry.get("save_report").call(args, ctx=ctx)

    # The fallback should have been called
    assert "[fallback to Notion]" in result, f"Expected fallback, got {result}"
    assert "saved to Notion" in result
    print("PASS: fallback triggered on refusal")


async def _test_save_report_fn_normal_save():
    """Test that normal save_report works without fallback."""
    from gateway.gateway import Gateway
    from gateway.gateway import GatewayConfig
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    config = GatewayConfig(
        model="test",
        temperature=0.7,
        num_ctx=4096,
        max_tool_rounds=5,
        owner="test",
        data_dir=tmp,
    )

    mock_llm = AsyncMock()
    mock_llm.return_value = MagicMock(content="test response")

    gw = Gateway(config, llm=mock_llm)

    # Register save_to_inbox
    async def mock_save_to_inbox(args, *, ctx):
        return f"saved to Notion: {args['title']}"

    save_to_inbox_skill = Skill(
        name="save_to_inbox",
        description="Save to Notion",
        parameters={"type": "object", "properties": {"title": {"type": "string"}, "content": {"type": "string"}}, "required": ["title"]},
        fn=mock_save_to_inbox,
    )
    gw.registry.add(save_to_inbox_skill)

    session = MagicMock()
    session.tool_allowlist = frozenset()
    session.system_extras = {}
    ctx = CallContext(gateway=gw, session=session, chat_id=12345)

    # Normal save (no tool_allowlist in extras = chat context)
    args = {"title": "Test Report", "body": "Some content that is long enough to pass the pre-save length check."}
    ctx.extras = {}

    with patch("core.autonomy.save_report", return_value="saved to vault: Zara/test.md"):
        result = await gw.registry.get("save_report").call(args, ctx=ctx)

    assert result == "saved to vault: Zara/test.md", f"Expected vault save, got {result}"
    print("PASS: normal save works without fallback")


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("_test_") and callable(fn):
            try:
                asyncio.run(fn())
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)