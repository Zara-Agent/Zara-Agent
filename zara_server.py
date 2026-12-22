"""
zara_server.py — Zara PWA Dashboard & Web Push Server
======================================================
Aiohttp server providing:
  • Session-authenticated dashboard (cookie-based, 7-day TTL)
  • Mode control  (casual / flirty / jarvis / pro + flirty-level 1-10)
  • Weather widget via Open-Meteo (Bangalore, no API key)
  • System stats  (battery, memory, storage via termux-api / procfs)
  • PWA manifest + service worker (both served auth-free)
  • Web Push API  (VAPID, Apple Web Push compatible — aud claim set per endpoint)

Run standalone:
    python zara_server.py

Or start from main.py:
    from zara_server import start_zara_server
    asyncio.create_task(start_zara_server())

Dependencies:
    aiohttp requests
    cryptography        # VAPID key generation
    pywebpush           # optional; degrades gracefully if absent
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import subprocess
import time
from datetime import datetime, timezone
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import requests
from aiohttp import web

from zara_server_app.config import (
    DATA_DIR,
    NASA_API_KEY,
    SESSION_TTL,
    STATS_RATE_LIMIT,
    STATS_RATE_WINDOW,
    WEATHER_LAT,
    WEATHER_LON,
    WEBHOOK_SECRET,
    WIDGET_HMAC_SECRET,
    ZARA_PASSWORD,
    ZARA_PORT,
    ZARA_PUBLIC_URL,
    _DATA_PATH,
    _MODE_FILE,
    _NOTIFS_FILE,
    _SUBS_FILE,
    _VAPID_FILE,
    logger,
)

from zara_server_app.gateway import (
    _build_pwa_gateway,
    _ensure_gateway,
    _get_gateway,
    _load_subagents,
)
from zara_server_app import gateway

from zara_server_app.auth import (
    _NO_AUTH,
    _WIDGET_SIG_TS_TOLERANCE,
    _get_session,
    _new_session,
    _sessions,
    _stats_hits,
    _stats_rate_limit_ok,
    _valid_session,
    _widget_signature_valid,
    auth_middleware,
)

from zara_server_app.store import (
    _load_mode,
    _load_notifs,
    _load_subs,
    _mode_state,
    _save_mode,
    _save_notif,
    _save_subs,
)
from zara_server_app import store

from zara_server_app.data import (
    _WMO_DESCS,
    _WMO_ICONS,
    _apod_cache,
    _fetch_apod,
    _fetch_weather,
    _get_stats,
    _weather_cache,
)

from zara_server_app.push import (
    _init_vapid,
    _send_push_to_sub,
    _vapid_private_pem,
)
from zara_server_app import push

from zara_server_app.login_page import _LOGIN_HTML

from zara_server_app.dashboard_page import _DASHBOARD_HTML

from zara_server_app.pwa_assets import (
    _FONTS_CSS,
    _ICON_PNG_B64,
    _MANIFEST,
    _SW_JS,
)

from zara_server_app.routes_pages import (
    _FONT_DIR,
    _FONT_FILES,
    _render_dashboard,
    handle_dashboard,
    handle_font_file,
    handle_fonts_css,
    handle_icon,
    handle_login_get,
    handle_login_post,
    handle_logout,
    handle_manifest,
    handle_ping,
    handle_sw,
)

from zara_server_app.routes_notify import (
    api_get_mode,
    api_notifications_clear,
    api_notifications_history,
    api_push_send,
    api_push_subscribe,
    api_set_mode,
    api_stats,
    api_vapid_key,
    api_weather,
)

from zara_server_app.routes_agents import (
    _PWA_AGENTS,
    api_agents_active,
    api_chat_history,
    api_chat_send,
    api_logs,
    api_run_sandbox,
    api_run_subagent,
    api_subagents,
    api_tools,
)

from zara_server_app.routes_shortcuts import (
    _drop_trigger,
    api_morning,
    api_sleep,
    api_wakeup,
)

from zara_server_app.routes_game import _cors, api_zara_game


async def handle_download(request: web.Request) -> web.Response:
    """Serve a file by its download token (share_file / filelinks).

    The token in the URL is the secret — bypasses the login wall (see
    auth_middleware). filelinks.resolve validates the token + expiry and
    refuses sensitive paths. Streamed as an attachment so phones download
    it rather than rendering it inline.
    """
    token = request.match_info.get("token", "")
    try:
        from core import filelinks
        path = filelinks.resolve(token)
    except Exception as e:  # noqa: BLE001
        return web.Response(text=f"download error: {e}", status=500)
    if path is None:
        return web.Response(text="link expired or not found", status=404)
    return web.FileResponse(
        path,
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


async def handle_preview(request: web.Request) -> web.Response:
    """Render a file by its token instead of downloading it.

    Same token store and same expiry as /dl/, but served INLINE so an agent's
    .html/.svg/.png artifact opens in the browser. A download link for an
    HTML page is useless on a phone: it saves a file the user cannot then
    open, which is why every generated page previously arrived un-viewable.

    Inline is a bigger capability than attachment — the browser executes what
    it is given — so the type must be on filelinks' deliberate allowlist.
    Anything else falls back to a download rather than being rendered.
    """
    token = request.match_info.get("token", "")
    try:
        from core import filelinks
        path = filelinks.resolve(token)
    except Exception as e:  # noqa: BLE001
        return web.Response(text=f"preview error: {e}", status=500)
    if path is None:
        return web.Response(text="link expired or not found", status=404)
    ctype = None
    try:
        from core import filelinks as _fl
        ctype = _fl.content_type_for(path)
    except Exception:  # noqa: BLE001
        ctype = None
    if not ctype:
        return web.FileResponse(
            path,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'})
    return web.FileResponse(path, headers={
        "Content-Type": ctype,
        "Content-Disposition": f'inline; filename="{path.name}"',
        # Draft artifacts change between runs; a cached old build looks like
        # the agent did nothing.
        "Cache-Control": "no-store",
        # It is our own generated page, but it is reachable over the public
        # tunnel by anyone holding the token, so keep it from being framed.
        "X-Frame-Options": "SAMEORIGIN",
    })


# ── App factory ───────────────────────────────────────────────────────────────

def make_app() -> web.Application:
    _load_mode()
    _init_vapid()

    # Import subagents so they register in subagent_base within this process
    try:
        import agents.filesystem_agent as filesystem_agent
        import agents.job_agent as job_agent
        import agents.gmail_agent as gmail_agent
        import agents.researcher_agent as researcher_agent
        logger.info("Registered all sub-agents successfully inside the server process")
    except Exception as e:
        logger.error(f"Failed to register sub-agents in server process: {e}", exc_info=True)

    store._push_subs = _load_subs()
    logger.info(f"Loaded {len(store._push_subs)} push subscription(s)")

    app = web.Application(middlewares=[auth_middleware])

    app.router.add_get("/",                          handle_dashboard)
    app.router.add_get("/dl/{token}",                handle_download)
    app.router.add_get("/p/{token}",                 handle_preview)
    app.router.add_post("/api/morning",              api_morning)
    app.router.add_get("/api/morning",               api_morning)
    app.router.add_post("/api/sleep",                api_sleep)
    app.router.add_get("/api/sleep",                 api_sleep)
    app.router.add_post("/api/wakeup",               api_wakeup)
    app.router.add_get("/api/wakeup",                api_wakeup)
    app.router.add_post("/api/zara-game",            api_zara_game)
    app.router.add_route("OPTIONS", "/api/zara-game", api_zara_game)
    app.router.add_get("/login",                     handle_login_get)
    app.router.add_post("/login",                    handle_login_post)
    app.router.add_post("/logout",                   handle_logout)
    app.router.add_get("/sw.js",                     handle_sw)
    app.router.add_get("/manifest.json",             handle_manifest)
    app.router.add_get("/fonts.css",                 handle_fonts_css)
    app.router.add_get("/fonts/{name}",              handle_font_file)
    app.router.add_get("/icon-192.png",              handle_icon)
    app.router.add_get("/icon-512.png",              handle_icon)
    app.router.add_get("/favicon.ico",               handle_icon)
    app.router.add_get("/apple-touch-icon.png",      handle_icon)
    app.router.add_get("/apple-touch-icon-precomposed.png", handle_icon)
    app.router.add_get("/apple-touch-icon-120x120.png", handle_icon)
    app.router.add_get("/apple-touch-icon-120x120-precomposed.png", handle_icon)
    app.router.add_get("/ping",                      handle_ping)

    # Mode — GET is no-auth (read by system_prompt.py); POST is session-auth
    app.router.add_get("/api/mode",                  api_get_mode)
    app.router.add_post("/api/mode",                 api_set_mode)

    # Push
    app.router.add_get("/api/push/vapid-public-key", api_vapid_key)
    app.router.add_post("/api/push/subscribe",       api_push_subscribe)
    app.router.add_post("/api/push/send",            api_push_send)

    # Data
    app.router.add_get("/api/weather",               api_weather)
    app.router.add_get("/api/stats",                 api_stats)
    
    # Control Panel API
    app.router.add_get("/api/subagents",             api_subagents)
    app.router.add_get("/api/agents/active",         api_agents_active)
    app.router.add_post("/api/run_subagent",         api_run_subagent)
    app.router.add_get("/api/logs",                  api_logs)
    app.router.add_post("/api/run_sandbox",          api_run_sandbox)
    app.router.add_get("/api/tools",                 api_tools)
    app.router.add_post("/api/chat",                 api_chat_send)
    app.router.add_get("/api/chat/history",          api_chat_history)
    app.router.add_get("/api/notifications/history", api_notifications_history)
    app.router.add_post("/api/notifications/clear",  api_notifications_clear)

    return app


# ── Public coroutine (called from main.py) ────────────────────────────────────

async def start_zara_server() -> None:
    app    = make_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", ZARA_PORT)
    await site.start()
    logger.info(f"Zara dashboard started on port {ZARA_PORT}")
    # Pre-build the v2 Gateway now (inside the loop, via the async factory)
    # so the first chat message doesn't pay the build cost — and so we never
    # hit the lazy run_until_complete path mid-request. Non-fatal: if the
    # build fails, the dashboard still serves; chat will report the error.
    try:
        await _ensure_gateway()
        logger.info("v2 Gateway pre-warmed for PWA chat")
    except Exception as e:
        logger.warning(f"gateway pre-warm failed (chat will retry lazily): {e}")
    print(f"✅ Zara dashboard:  http://0.0.0.0:{ZARA_PORT}")
    print(f"🌐 Public URL:      {ZARA_PUBLIC_URL}")
    if push._vapid_public:
        print(f"🔑 VAPID public:   {push._vapid_public[:30]}…")
    else:
        print("⚠️  VAPID unavailable — pip install cryptography pywebpush")


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback, sys
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=logging.DEBUG,
    )

    async def _main():
        try:
            await start_zara_server()
        except Exception as e:
            print(f"STARTUP ERROR: {e}", flush=True)
            traceback.print_exc()
            sys.exit(1)
        print("Running — Ctrl+C to stop", flush=True)
        try:
            while True:
                await asyncio.sleep(60)
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nShutting down.")

    try:
        asyncio.run(_main())
    except Exception as e:
        print(f"FATAL: {e}", flush=True)
        traceback.print_exc()
