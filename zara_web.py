#!/usr/bin/env python3
"""zara_web — a desktop-style chat app for Zara.

Serves a single-page chat UI plus a streaming endpoint. Open it from the
laptop over Tailscale and "Install app" in the browser: it then runs in its
own window with no address bar, which is the Claude-desktop feel without
shipping an Electron build to a Pi.

It is the SAME Zara: the real chat_id, so history rehydrates from the same
store and turns written here show up on Telegram and vice versa.

Runs as its own process on :8092 rather than inside zara_server, so a bug
here cannot take the bot down, and it needs no session-cookie auth.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from aiohttp import web

sys.path.insert(0, os.environ.get("ZARA_REPO", "/opt/zara"))

from gateway.gateway import Gateway, GatewayConfig          # noqa: E402
from core.system_prompt import build_system_prompt          # noqa: E402

LOG = logging.getLogger("zara_web")
HOST = os.environ.get("ZARA_WEB_HOST", "0.0.0.0")
PORT = int(os.environ.get("ZARA_WEB_PORT", "8092"))
CHAT_ID = int(os.environ.get("ZARA_WEB_CHAT_ID", "123456789"))

# How many recent turns a COLD session starts with -- 0, i.e. none.
#
# The gateway default is 60, and on this surface that is what drove the loop she
# was stuck in from 09-19 onward: every assistant turn in the recent window read
# "<his message> 😏 <the same line>", so each new message got the same shape
# back. She was not degenerating, she was imitating the pattern the context
# demonstrated -- which is why switching the model changed nothing (a stronger
# model imitates a demonstrated pattern better, not worse), and why New chat
# never helped (it drops the session, and the next turn rehydrates the same
# turns straight back in).
#
# The orb passes 0 for this same bug -- see GatewayConfig.rehydrate_turns -- and
# this surface can afford it too: the transcript you read comes from
# /api/history, not from the model's buffer, and the buffer only starts cold on
# the first turn after a restart. Nothing is deleted: her long-term memory, the
# recall index and the Telegram thread are untouched.
REHYDRATE_TURNS = int(os.environ.get("ZARA_WEB_REHYDRATE_TURNS", "0"))
UI = Path(__file__).with_name("zara_web_ui.html")

_gw: Gateway | None = None
_lock = asyncio.Lock()


async def gateway() -> Gateway:
    global _gw
    if _gw is None:
        _gw = await Gateway.from_config_async(
            GatewayConfig(persona=build_system_prompt,
                          rehydrate_turns=REHYDRATE_TURNS))
        # from_config_async attaches NO memory store. Without one there is no
        # history and no rehydration, so the app would be a DIFFERENT Zara
        # with a blank past. main_v2 opens Store() at cwd/.memory; same here.
        try:
            from memory_layer.store import Store
            _gw.memory_store = Store()
            LOG.info("memory store: %s", _gw.memory_store.base_dir)
        except Exception as e:  # noqa: BLE001
            LOG.warning("memory store unavailable (no history): %s", e)
        try:
            from memory_layer.bootstrap import BootstrapStore
            _gw.bootstrap_store = BootstrapStore()
        except Exception as e:  # noqa: BLE001
            LOG.warning("bootstrap store unavailable: %s", e)
        LOG.info("gateway ready: %d skills, model=%s, rehydrate=%d",
                 len(_gw.registry), _gw.config.model, REHYDRATE_TURNS)
    return _gw


async def index(request: web.Request) -> web.Response:
    return web.Response(text=UI.read_text(), content_type="text/html")


async def meta(request: web.Request) -> web.Response:
    gw = await gateway()
    return web.json_response({"model": gw.config.model,
                              "skills": len(gw.registry),
                              "chat_id": CHAT_ID})


async def history(request: web.Request) -> web.Response:
    """Recent turns, so opening the app shows the conversation already in
    progress rather than a blank page."""
    gw = await gateway()
    out = []
    try:
        store = gw.memory_store
        rows = (store.recent_turn_triples(max_days=3, limit=30, max_chars=2000)
                if store and hasattr(store, "recent_turn_triples") else [])
        if rows:
            # Only the session still going: nothing from before a long silence
            # or a "New chat", and nothing a stranger posted to the game chat.
            import time
            from gateway.gateway import _load_session_modes, _session_gap_s
            from memory_layer.sessions import drop_untrusted, live_rows
            floor = float((_load_session_modes().get(str(CHAT_ID)) or {})
                          .get("reset_at") or 0.0)
            rows = live_rows(drop_untrusted(store, rows), now=time.time(),
                             gap_s=_session_gap_s(), floor=floor)
        for role, content, ts in rows:
            out.append({"role": "user" if role == "user" else "assistant",
                        "text": content, "ts": ts})
    except Exception as e:                                   # noqa: BLE001
        LOG.warning("history unavailable: %s", e)
    return web.json_response(out)


async def send(request: web.Request) -> web.StreamResponse:
    """Stream a turn back as server-sent events."""
    try:
        body = await request.json()
    except Exception:                                        # noqa: BLE001
        return web.json_response({"error": "bad json"}, status=400)
    text = (body.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "empty"}, status=400)

    gw = await gateway()
    resp = web.StreamResponse(status=200)
    resp.content_type = "text/event-stream"
    resp.headers["Cache-Control"] = "no-cache"
    await resp.prepare(request)

    gone = {"v": False}

    async def emit(kind: str, data):
        # The client can vanish at any moment (stop button, closed tab). That
        # is not a model failure: if the write fails we mark the client gone
        # and stay quiet, so the exception never reaches the agent loop and
        # gets persisted as a fake assistant turn.
        if gone["v"]:
            return
        try:
            await resp.write(
                f"data: {json.dumps({'t': kind, 'd': data})}\n\n".encode())
        except (ConnectionResetError, RuntimeError, OSError) as e:
            gone["v"] = True
            LOG.info("client disconnected mid-turn (%s) — finishing quietly",
                     type(e).__name__)

    # One turn at a time — the gateway session is not re-entrant.
    if _lock.locked():
        await emit("error", "busy — one message at a time")
        await resp.write_eof()
        return resp

    async with _lock:
        started = time.perf_counter()

        async def on_token(chunk):
            if chunk is None:
                await emit("tools", "working")
                return
            await emit("tok", chunk)

        try:
            res = await gw.handle_user_message(CHAT_ID, text, on_token=on_token)
            reply = (getattr(res, "reply", None)
                     or getattr(res, "assistant_text", "") or "")
            calls = []
            for tc in (getattr(res, "tool_calls", None) or []):
                args = tc.get("args")
                calls.append({
                    "name": tc.get("name"),
                    "status": tc.get("status"),
                    # keep it small; the UI only needs enough to judge it
                    "args": (json.dumps(args)[:400] if args else ""),
                })
            await emit("done", {
                "text": reply,
                "tools": [c["name"] for c in calls],
                "calls": calls,
                "rounds": getattr(res, "rounds", None),
                "prompt_tokens": getattr(res, "prompt_tokens", None),
                "completion_tokens": getattr(res, "completion_tokens", None),
                "num_ctx": _num_ctx(gw),
                "ms": int((time.perf_counter() - started) * 1000)})
        except Exception as e:                               # noqa: BLE001
            LOG.exception("turn failed")
            await emit("error", f"{type(e).__name__}: {e}")
    try:
        await resp.write_eof()
    except Exception:                                        # noqa: BLE001
        pass
    return resp


def _num_ctx(gw=None) -> int | None:
    """Read the real context window off the running loop.

    NUM_CTX is not a config var -- main_v2 passes num_ctx=65536 directly to
    the AgentLoop -- so asking core.config returned None and the UI showed no
    context usage at all.
    """
    for obj in (getattr(gw, "loop", None), gw):
        v = getattr(obj, "num_ctx", None)
        if v:
            try:
                return int(v)
            except Exception:  # noqa: BLE001
                pass
    return None


async def reset(request: web.Request) -> web.Response:
    """New chat: start a new session.

    Deliberately does NOT touch the store on disk — her long-term memory and
    the Telegram thread are the same data, and a UI button has no business
    deleting them. Earlier turns are simply no longer loaded into the chat.
    """
    if (getattr(request, "headers", None) or {}).get("Cf-Connecting-Ip"):
        # Arrived through the Cloudflare tunnel. This app is meant for the LAN
        # and tailnet, and a reset is saved for good, so refuse it.
        return web.json_response({"ok": False, "error": "not allowed here"}, status=403)
    gw = await gateway()
    dropped = CHAT_ID in gw.sessions
    gw.new_session(CHAT_ID)
    return web.json_response({"ok": True, "dropped": dropped})


async def sysprompt(request: web.Request) -> web.Response:
    """What she is actually running, read-only. Useful when a reply looks odd
    and you want to see the instructions behind it."""
    try:
        text = build_system_prompt(chat_id=CHAT_ID, surface="web")
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": str(e)[:200]}, status=500)
    return web.json_response({"text": text, "chars": len(text),
                              "approx_tokens": len(text) // 4})


# Measured on this key 2026-08-16. `grounding` is the honesty-eval score:
# does it call a tool instead of answering from memory.
MODELS = [
    {"id": "nvidia/nemotron-3-ultra-550b-a55b",   "label": "nemotron-3-ultra 550B",
     "note": "grounding 3/3 · current default", "grounding": "3/3"},
    {"id": "nvidia/nemotron-3-super-120b-a12b",   "label": "nemotron-3-super 120B",
     "note": "faster, but fabricates (1-2/3)", "grounding": "1-2/3"},
    {"id": "minimaxai/minimax-m3",                "label": "minimax-m3",
     "note": "grounding 3/3, slower", "grounding": "3/3"},
    {"id": "nvidia/nemotron-3.5-lightning-30b-a3b", "label": "lightning 30B",
     "note": "fastest, weak grounding (2/3)", "grounding": "2/3"},
]


async def settings_get(request: web.Request) -> web.Response:
    gw = await gateway()
    cur = getattr(gw.loop, "model", None) or gw.config.model
    try:
        from core import config as cfg
        roles = {"coding": getattr(cfg, "CODING_MODEL", None),
                 "reasoning": getattr(cfg, "REASONING_MODEL", None),
                 "vision": getattr(cfg, "VISION_MODEL", None)}
    except Exception:  # noqa: BLE001
        roles = {}
    return web.json_response({
        "model": cur, "models": MODELS, "roles": roles,
        "num_ctx": _num_ctx(gw), "skills": len(gw.registry),
        "chat_id": CHAT_ID,
    })


async def settings_set(request: web.Request) -> web.Response:
    """Switch the orchestrator model for the next turn.

    Session-scoped on purpose: not written to .agent_env, so a restart goes
    back to the configured default and a UI click can never quietly change
    what the bot boots with.
    """
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return web.json_response({"error": "bad json"}, status=400)
    want = (body.get("model") or "").strip()
    if want not in {m["id"] for m in MODELS}:
        return web.json_response({"error": "unknown model"}, status=400)
    gw = await gateway()
    try:
        gw.loop.model = want
        gw.config.model = want
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": str(e)[:200]}, status=500)
    LOG.info("orchestrator model switched to %s (session only)", want)
    return web.json_response({"ok": True, "model": want})


def make_app() -> web.Application:
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_get("/", index)
    app.router.add_get("/api/meta", meta)
    app.router.add_get("/api/history", history)
    app.router.add_post("/api/send", send)
    app.router.add_post("/api/reset", reset)
    app.router.add_get("/api/sysprompt", sysprompt)
    app.router.add_get("/api/settings", settings_get)
    app.router.add_post("/api/settings", settings_set)
    return app


def main() -> None:
    logging.basicConfig(level="INFO",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOG.info("zara_web on %s:%d (chat %s)", HOST, PORT, CHAT_ID)
    web.run_app(make_app(), host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
