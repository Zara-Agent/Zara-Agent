"""mcp_server.py — Model Context Protocol server for Zara.

Exposes Zara's SAFE web-research tools (search / fetch / deep_research) over
the MCP Streamable-HTTP transport so external MCP clients — Claude (desktop,
Claude Code, claude.ai) AND ChatGPT (Developer Mode / deep-research
connectors) — can use Zara's research stack as a connector.

Why hand-rolled JSON-RPC instead of the `mcp` SDK: the phone can't pip-install
(installs are blocked by design), but it already has aiohttp (the webhook uses
it). MCP Streamable HTTP is just JSON-RPC 2.0 over HTTP POST, so we implement
the handful of methods directly: initialize / tools/list / tools/call / ping.

ChatGPT compatibility: the `search` and `fetch` tools follow ChatGPT's
connector contract exactly — `search` returns {"results":[{id,title,url}]} as
JSON text, `fetch` returns {id,title,text,url,metadata} as JSON text — so this
doubles as a ChatGPT "deep research" connector. `deep_research` is a bonus
tool any MCP client can call.

SECURITY (hard rules — do not relax):
  - WEB-ONLY, with ONE deliberate exception: `archive_memory` triggers a
    memory backup. No memory CONTENT ever crosses the tunnel — the tool
    returns only a status, and the push goes phone→GitHub over HTTPS, not
    over this tunnel. No telegram sends, no credentials, no gateway chat.
    (Hard rule 7 — memory content never crosses the tunnel — stays intact.)
  - Bearer-token auth on EVERY call. Set ZARA_MCP_TOKEN in ~/.agent_env. The
    server refuses to start without it (so it can't be left wide open).

Run:  python3 -u mcp_server.py    (ZARA_MCP_PORT, default 8765)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os

import requests
from aiohttp import web

from core.config import OLLAMA_URL, MODEL
from utils.web_utils import search_structured, web_fetch

logger = logging.getLogger("mcp_server")

# We advertise the latest spec rev but echo the client's requested version
# back when they ask for one we understand (maximises client compatibility).
_DEFAULT_PROTOCOL = "2025-06-18"
_KNOWN_PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}
SERVER_NAME = "zara-research"
SERVER_VERSION = "1.0.0"


def _token() -> str:
    return os.environ.get("ZARA_MCP_TOKEN", "").strip()


# ── tool schemas (advertised via tools/list) ──────────────────────────────────
TOOLS_SCHEMA = [
    {
        "name": "search",
        "description": (
            "Search the live web (Google News for current events, Wikipedia "
            "for background) and return ranked results. Use this to find "
            "sources, then `fetch` a result's id to read it."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "the search query"},
                "num_results": {"type": "integer", "description": "max results (default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch",
        "description": (
            "Fetch and return the readable text of a web page. Pass the `id` "
            "(a URL) returned by `search`, or any URL directly."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "the URL to fetch (a search result id)"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "deep_research",
        "description": (
            "Run iterative multi-source research on a topic (plan → search → "
            "fetch → reflect → cited synthesis) and return a Markdown report "
            "with sources. Slower (30–90s) but thorough."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "the research topic / question"},
                "rounds": {"type": "integer", "description": "search rounds (default 2)"},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "archive_memory",
        "description": (
            "Back up Zara's local memory to the private GitHub archive "
            "(commit + push). Returns ONLY a status (files/commit/push) — no "
            "memory content. Requires GITHUB_MEMORY_TOKEN to be configured."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prune": {"type": "boolean",
                          "description": "delete local day files after a successful push (default false)"},
            },
        },
    },
]


# ── llm for deep_research (local ollama, same as the researcher agent) ─────────
async def _llm_async(messages, temperature: float = 0.4, ctx: int = 16384) -> str:
    def _call() -> str:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "messages": messages, "stream": False,
                  "options": {"temperature": temperature, "num_ctx": ctx}},
            timeout=120,
        )
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "") or ""
    return await asyncio.get_event_loop().run_in_executor(None, _call)


# ── tool dispatch ─────────────────────────────────────────────────────────────
async def _call_tool(name: str, args: dict) -> list[dict]:
    loop = asyncio.get_event_loop()
    if name == "search":
        query = (args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        n = int(args.get("num_results") or 5)
        items = await loop.run_in_executor(None, search_structured, query, n)
        results = [{
            "id": it.get("url") or it.get("title", ""),
            "title": it.get("title", ""),
            "url": it.get("url", ""),
            # ChatGPT shows `text` as the snippet preview
            "text": it.get("snippet", "") or it.get("title", ""),
        } for it in items if (it.get("url") or it.get("title"))]
        return [{"type": "text", "text": json.dumps({"results": results})}]

    if name == "fetch":
        url = (args.get("id") or args.get("url") or "").strip()
        if not url:
            raise ValueError("id (a URL) is required")
        text = await loop.run_in_executor(None, lambda: web_fetch(url, "", False))
        doc = {"id": url, "title": url, "text": text, "url": url, "metadata": {}}
        return [{"type": "text", "text": json.dumps(doc)}]

    if name == "deep_research":
        topic = (args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")
        from agents.deep_research import deep_research
        # Default to ONE round over the connector: Cloudflare's edge times
        # out a request at ~100s (error 524), and a 2-round run + synthesis
        # on the cloud model can exceed that. One round stays well under it;
        # callers who can tolerate the latency may pass rounds=2.
        rounds = int(args.get("rounds") or 1)
        report, sources = await deep_research(
            topic, _llm_async, rounds=rounds, progress=None)
        tail = ""
        if sources:
            tail = "\n\n---\nSources:\n" + "\n".join(f"- {s}" for s in sources)
        return [{"type": "text", "text": (report or "(no report)") + tail}]

    if name == "archive_memory":
        # The ONE non-web tool: trigger a memory backup. It returns only a
        # STATUS (no memory content), and the push goes phone→GitHub over
        # HTTPS — NOT over this tunnel — so no memory content crosses the
        # cloudflared tunnel (hard rule 7 stays intact).
        # 2026-07-30: this used to call memory_layer.archive.archive_to_github,
        # which resolves its target via load_repo() → GITHUB_MEMORY_REPO →
        # youruser/zara-memory. That is NOT where backups go any more: the live
        # backup is /usr/local/bin/zara-memory-sync.sh → Zara-Agent/Zara-Memories
        # @ memory-auto-sync, run by a systemd timer daily at 03:32. Two backup
        # paths pointing at two repos meant the one Zara could trigger herself
        # wrote to a repo nobody reads — its last commit was 39 days old while
        # the real backup ran nightly. One path now, the same one the timer uses.
        # The script runs as `youruser`, same user as this process, so no sudo.
        import shutil
        import subprocess
        script = "/usr/local/bin/zara-memory-sync.sh"
        if not shutil.which(script) and not os.path.isfile(script):
            return [{"type": "text", "text": f"archive failed: {script} not found"}]

        def _run():
            return subprocess.run([script], capture_output=True, text=True,
                                  timeout=300)
        try:
            res = await loop.run_in_executor(None, _run)
        except Exception as e:
            return [{"type": "text", "text": f"archive failed: {e}"}]
        # The script logs one status line; hand back its tail, not the whole log,
        # and never any memory content.
        tail = (res.stdout or res.stderr or "").strip().splitlines()
        status = tail[-1] if tail else f"exit={res.returncode}"
        return [{"type": "text", "text": f"rc={res.returncode} {status}"}]

    raise ValueError(f"unknown tool: {name}")


# ── JSON-RPC method dispatch ──────────────────────────────────────────────────
async def _dispatch(msg: dict):
    """Return a JSON-RPC response dict, or None for a notification."""
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        want = params.get("protocolVersion")
        proto = want if want in _KNOWN_PROTOCOLS else _DEFAULT_PROTOCOL
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": proto,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }}

    if method and method.startswith("notifications/"):
        return None  # notifications get no response

    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS_SCHEMA}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            content = await _call_tool(name, args)
            return {"jsonrpc": "2.0", "id": mid,
                    "result": {"content": content, "isError": False}}
        except Exception as e:  # tool errors ride INSIDE result (MCP convention)
            logger.warning("tool %s failed: %s", name, e)
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"error: {e}"}],
                "isError": True}}

    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}


# ── HTTP layer ────────────────────────────────────────────────────────────────
def _authorized(request: web.Request) -> bool:
    tok = _token()
    if not tok:
        return False  # never serve without a configured token
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        if auth[7:].strip() == tok:
            return True
    # header-less clients may pass ?key=… (kept off the path, out of logs)
    return request.query.get("key", "") == tok


async def _respond(request: web.Request, payload: dict) -> web.StreamResponse:
    """Reply as SSE if the client asked for it, else plain JSON. Both are
    valid Streamable-HTTP server replies; supporting SSE keeps the stricter
    ChatGPT/Claude streaming clients happy."""
    accept = request.headers.get("Accept", "")
    if "text/event-stream" in accept:
        resp = web.StreamResponse(status=200, headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        })
        await resp.prepare(request)
        await resp.write(f"event: message\ndata: {json.dumps(payload)}\n\n".encode())
        await resp.write_eof()
        return resp
    return web.json_response(payload)


async def handle_mcp(request: web.Request) -> web.StreamResponse:
    if not _authorized(request):
        return web.json_response(
            {"jsonrpc": "2.0", "id": None,
             "error": {"code": -32001, "message": "unauthorized"}}, status=401)
    try:
        msg = await request.json()
    except Exception:
        return web.json_response(
            {"jsonrpc": "2.0", "id": None,
             "error": {"code": -32700, "message": "parse error"}}, status=400)

    # support a JSON-RPC batch (a list of messages)
    if isinstance(msg, list):
        out = []
        for m in msg:
            r = await _dispatch(m)
            if r is not None:
                out.append(r)
        if not out:
            return web.Response(status=202)
        return web.json_response(out)

    resp = await _dispatch(msg)
    if resp is None:
        return web.Response(status=202)  # notification ack
    return await _respond(request, resp)


async def handle_get(request: web.Request) -> web.Response:
    # Streamable HTTP allows a GET to open a server→client stream; we don't
    # push server-initiated messages, so politely decline. Clients fall back
    # to POST-only, which is all our tools need.
    return web.Response(status=405, text="POST JSON-RPC 2.0 to this endpoint")


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "server": SERVER_NAME,
                              "version": SERVER_VERSION,
                              "tools": [t["name"] for t in TOOLS_SCHEMA]})


def build_app() -> web.Application:
    app = web.Application()
    app.router.add_post("/mcp", handle_mcp)
    app.router.add_get("/mcp", handle_get)
    app.router.add_get("/healthz", handle_health)
    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    if not _token():
        logger.error("ZARA_MCP_TOKEN is not set — refusing to start. "
                     "Add it to ~/.agent_env first.")
        raise SystemExit(1)
    port = int(os.environ.get("ZARA_MCP_PORT", "8765"))
    logger.info("Zara MCP server starting on :%d (tools: %s)",
                port, ", ".join(t["name"] for t in TOOLS_SCHEMA))
    web.run_app(build_app(), host="0.0.0.0", port=port, print=None)


if __name__ == "__main__":
    main()
