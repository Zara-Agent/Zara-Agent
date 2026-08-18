"""core/mcp_client.py — let Zara USE other people's MCP servers.

Zara has served MCP since the start (zara-mcp.service) but could never
consume it: she could be a tool, not hold one. That was the last genuine
borrow left from Hermes in the 2026-07-25 gap analysis, and it is the one
with the highest ceiling — every MCP server anyone publishes becomes a
skill she can call, without writing an adapter per service.

Shape: a server's tools are discovered at startup and each becomes a normal
gateway Skill, so everything downstream — the registry, the long-tail
promotion, the status line, the honesty gates — treats them exactly like
her own tools. Nothing else in the system needs to know MCP exists.

Names are prefixed ``mcp__<server>__<tool>``. The prefix is not decoration:
it keeps a third-party tool from silently shadowing one of Zara's 230, and
it makes the provenance of a call obvious in a log.

Registered long-tail (``always_on=False``) on purpose. Her system prompt is
already ~21k tokens; a server exposing forty tools would push conversation
history out of the window, which is exactly the bug that
ZARA_NUM_CTX=65536 was raised to fix.

Config — ``$AGENT_DATA_DIR/mcp_servers.json``:

    {
      "filesystem": {"command": "npx",
                     "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]},
      "docs":       {"url": "https://example.com/mcp"}
    }

Absent file means no servers and no cost. ZARA_MCP_CLIENT=0 disables it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

CALL_TIMEOUT_S = float(os.environ.get("ZARA_MCP_CALL_TIMEOUT", "60"))
CONNECT_TIMEOUT_S = float(os.environ.get("ZARA_MCP_CONNECT_TIMEOUT", "30"))


def enabled() -> bool:
    return (os.environ.get("ZARA_MCP_CLIENT", "1") or "1").strip() != "0"


def config_path() -> Path:
    return Path(os.environ.get("AGENT_DATA_DIR", ".")) / "mcp_servers.json"


def load_config(path: Optional[Path] = None) -> dict:
    """Server specs, or {} when unconfigured. Never raises — a broken config
    must not stop the bot from starting."""
    p = Path(path) if path else config_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        logger.warning("mcp: unreadable config %s: %s", p, e)
        return {}


def skill_name(server: str, tool: str) -> str:
    safe = lambda s: "".join(c if (c.isalnum() or c == "_") else "_" for c in s)
    return f"mcp__{safe(server)}__{safe(tool)}"


def _text_of(result: Any) -> str:
    """Flatten an MCP CallToolResult into text Zara's loop can read.

    An MCP tool returns typed content blocks; her tool protocol is strings.
    Non-text blocks are named rather than dropped, so an image result reads
    as "[image]" instead of vanishing and looking like an empty success —
    a silent empty result is the failure shape this codebase keeps hitting.
    """
    parts: list[str] = []
    for block in (getattr(result, "content", None) or []):
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
        else:
            parts.append(f"[{getattr(block, 'type', 'content')}]")
    out = "\n".join(p for p in parts if p).strip()
    if getattr(result, "isError", False):
        return f"❌ {out or 'the MCP tool reported an error'}"
    return out or "(the tool returned no content)"


class MCPClient:
    """Holds live sessions to configured MCP servers."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.sessions: dict[str, Any] = {}
        self.tools: dict[str, list] = {}
        self.errors: dict[str, str] = {}

    async def connect(self, name: str, spec: dict) -> list:
        """Open one server and return its tools. Raises on failure."""
        from mcp import ClientSession, StdioServerParameters
        if spec.get("url"):
            from mcp.client.streamable_http import streamablehttp_client
            read, write, _ = await self._stack.enter_async_context(
                streamablehttp_client(spec["url"]))
        else:
            from mcp.client.stdio import stdio_client
            params = StdioServerParameters(
                command=spec["command"],
                args=list(spec.get("args") or []),
                env={**os.environ, **(spec.get("env") or {})},
            )
            read, write = await self._stack.enter_async_context(
                stdio_client(params))
        session = await self._stack.enter_async_context(
            ClientSession(read, write))
        await session.initialize()
        listing = await session.list_tools()
        self.sessions[name] = session
        self.tools[name] = list(listing.tools)
        return self.tools[name]

    async def connect_all(self, config: Optional[dict] = None) -> dict:
        """Connect every configured server. One bad server must not stop the
        others, or a typo in a third-party command takes all of MCP down."""
        cfg = config if config is not None else load_config()
        for name, spec in (cfg or {}).items():
            try:
                tools = await asyncio.wait_for(
                    self.connect(name, spec), timeout=CONNECT_TIMEOUT_S)
                logger.info("mcp: connected %r — %d tool(s): %s", name,
                            len(tools), ", ".join(t.name for t in tools[:8]))
            except Exception as e:  # noqa: BLE001
                self.errors[name] = f"{type(e).__name__}: {e}"
                logger.warning("mcp: could not connect %r: %s", name, e)
        return self.tools

    async def call(self, server: str, tool: str, args: dict) -> str:
        session = self.sessions.get(server)
        if session is None:
            return f"❌ MCP server {server!r} is not connected"
        try:
            result = await asyncio.wait_for(
                session.call_tool(tool, args or {}), timeout=CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            return f"❌ {server}.{tool} timed out after {CALL_TIMEOUT_S:.0f}s"
        except Exception as e:  # noqa: BLE001
            return f"❌ {server}.{tool} failed: {type(e).__name__}: {e}"
        return _text_of(result)

    def build_skills(self, Skill) -> list:
        """Wrap every discovered tool as a gateway Skill."""
        made = []
        for server, tools in self.tools.items():
            for tool in tools:
                made.append(self._skill_for(Skill, server, tool))
        return made

    def _skill_for(self, Skill, server: str, tool):
        schema = dict(getattr(tool, "inputSchema", None) or {})
        props = schema.get("properties") or {}
        required = list(schema.get("required") or [])
        desc = (getattr(tool, "description", "") or "").strip()

        async def _fn(args, *, ctx=None, _s=server, _t=tool.name):
            return await self.call(_s, _t, args or {})

        return Skill(
            skill_name(server, tool.name),
            f"[{server} · MCP] {desc}"[:900],
            {"properties": props, "required": required},
            _fn,
            category="mcp",
            always_on=False,
            tags=["mcp", server],
        )

    async def close(self) -> None:
        try:
            await self._stack.aclose()
        except Exception as e:  # noqa: BLE001
            logger.debug("mcp: close: %s", e)
        self.sessions.clear()


async def attach(gateway) -> Optional[MCPClient]:
    """Connect configured servers and register their tools on the gateway.

    Returns the client (so the caller can close it) or None when MCP is off
    or unconfigured. Never raises: a third-party server must not be able to
    stop Zara from starting.
    """
    if not enabled():
        logger.info("mcp client: disabled (ZARA_MCP_CLIENT=0)")
        return None
    cfg = load_config()
    if not cfg:
        return None
    try:
        from gateway.skill import Skill
    except Exception as e:  # noqa: BLE001
        logger.warning("mcp: no Skill class (%s)", e)
        return None
    client = MCPClient()
    try:
        await client.connect_all(cfg)
        skills = client.build_skills(Skill)
        for sk in skills:
            gateway.registry.add(sk)
        logger.info("mcp client: registered %d tool(s) from %d server(s)%s",
                    len(skills), len(client.sessions),
                    f"; {len(client.errors)} failed" if client.errors else "")
        return client
    except Exception as e:  # noqa: BLE001
        logger.warning("mcp client: attach failed: %s", e)
        return client
