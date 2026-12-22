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


# ── Template renderer ─────────────────────────────────────────────────────────

def _render_dashboard() -> str:
    """Inject dynamic JS vars into the dashboard template.

    The dashboard NEVER embeds WEBHOOK_SECRET or WIDGET_HMAC_SECRET. The
    HMAC secret is held only on the server; the widget snippet is shown
    on the dashboard as a static template (no secret values substituted)
    so the page source contains neither credential.
    """
    js_vars = (
        f"const VAPID_PUBLIC = {json.dumps(push._vapid_public or '')};\n"
        f"let ZARA_MODE    = {json.dumps(_mode_state['mode'])};\n"
    )
    return _DASHBOARD_HTML.replace("/* ZARA_DYNAMIC_VARS */", js_vars)


# ── Route handlers ────────────────────────────────────────────────────────────

async def handle_login_get(request: web.Request) -> web.Response:
    if _get_session(request):
        raise web.HTTPFound("/")
    return web.Response(
        text=_LOGIN_HTML.replace("__ERROR__", ""),
        content_type="text/html",
    )


async def handle_login_post(request: web.Request) -> web.Response:
    data = await request.post()
    pwd  = str(data.get("password", ""))
    # Constant-time comparison via hash
    if (hashlib.sha256(pwd.encode()).hexdigest()
            != hashlib.sha256(ZARA_PASSWORD.encode()).hexdigest()):
        html = _LOGIN_HTML.replace(
            "__ERROR__", '<div class="error">Incorrect password</div>'
        )
        return web.Response(text=html, content_type="text/html", status=401)
    token = _new_session()
    resp  = web.HTTPFound("/")
    resp.set_cookie("zara_session", token, max_age=SESSION_TTL,
                    httponly=True, samesite="Lax")
    return resp


async def handle_logout(request: web.Request) -> web.Response:
    token = request.cookies.get("zara_session")
    if token:
        _sessions.pop(token, None)
    resp = web.HTTPFound("/login")
    resp.del_cookie("zara_session")
    return resp


async def handle_dashboard(request: web.Request) -> web.Response:
    return web.Response(text=_render_dashboard(), content_type="text/html")


async def handle_sw(request: web.Request) -> web.Response:
    return web.Response(
        text=_SW_JS,
        content_type="application/javascript",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Service-Worker-Allowed": "/",
        },
    )


async def handle_manifest(request: web.Request) -> web.Response:
    return web.json_response(_MANIFEST)

# Only these may be served from the fonts directory. An allowlist rather than
# joining the request path onto a directory: the latter is one ".." away from
# handing out arbitrary files.
_FONT_FILES = frozenset({
    "Outfit-latin.woff2", "Outfit-latin-ext.woff2",
    "FiraCode-latin.woff2", "FiraCode-latin-ext.woff2",
    "OFL-Outfit.txt", "OFL-FiraCode.txt",
})
_FONT_DIR = Path(__file__).resolve().parent / "fonts"


async def handle_fonts_css(request: web.Request) -> web.Response:
    return web.Response(
        text=_FONTS_CSS,
        content_type="text/css",
        headers={"Cache-Control": "max-age=86400"},
    )


async def handle_font_file(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "")
    if name not in _FONT_FILES:
        return web.Response(text="not found", status=404)
    path = _FONT_DIR / name
    if not path.is_file():
        return web.Response(text="not found", status=404)
    return web.FileResponse(path, headers={
        # Python's mimetypes table has no .woff2 entry, so without this the
        # font goes out as application/octet-stream.
        "Content-Type": "font/woff2" if name.endswith(".woff2") else "text/plain",
        # A year: the filename changes if the font ever does.
        "Cache-Control": "public, max-age=31536000, immutable",
    })


async def handle_icon(request: web.Request) -> web.Response:
    return web.Response(
        body=base64.b64decode(_ICON_PNG_B64),
        content_type="image/png",
        headers={"Cache-Control": "max-age=86400"},
    )


async def handle_ping(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "alive",
        "time":   datetime.now().isoformat(),
        "mode":   _mode_state["mode"],
    })


# ── API: mode ─────────────────────────────────────────────────────────────────

async def api_get_mode(request: web.Request) -> web.Response:
    return web.json_response(_mode_state)


async def api_set_mode(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)
    mode = data.get("mode", _mode_state["mode"])
    # Validate against the canonical overlay list, NOT a local copy.  The old
    # hardcoded tuple omitted 'flirty' and 'hermes', and a 'flirty' -> 'friday'
    # remap ran ahead of it — left over from when flirty wasn't a real mode.
    # Since _MODE_FILE is the same zara_mode.json that Telegram's /mode writes,
    # that remap silently rewrote a just-set flirty back to friday.
    from core.system_prompt import VALID_MODES
    if mode not in VALID_MODES:
        return web.json_response({"error": f"unknown mode: {mode}"}, status=400)
    _mode_state["mode"] = mode
    _save_mode()
    return web.json_response({"status": "ok", **_mode_state})


# ── API: VAPID public key ─────────────────────────────────────────────────────

async def api_vapid_key(request: web.Request) -> web.Response:
    if not push._vapid_public:
        return web.json_response({"error": "VAPID not initialised"}, status=503)
    return web.json_response({"publicKey": push._vapid_public})


# ── API: push subscribe ───────────────────────────────────────────────────────

async def api_push_subscribe(request: web.Request) -> web.Response:
    try:
        sub = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)
    endpoint = sub.get("endpoint")
    if not endpoint:
        return web.json_response({"error": "missing endpoint"}, status=400)
    # Replace existing subscription for the same endpoint
    store._push_subs = [s for s in store._push_subs if s.get("endpoint") != endpoint]
    store._push_subs.append(sub)
    _save_subs(store._push_subs)
    logger.info(f"Push subscription registered: {endpoint[:70]}")
    return web.json_response({"status": "ok", "subscriptions": len(store._push_subs)})


# ── API: push send ────────────────────────────────────────────────────────────

async def api_push_send(request: web.Request) -> web.Response:
    """
    Send a push notification to all registered devices.
    Auth: X-Secret header (for agent.py / webhook.py) OR valid session cookie.
    """
    secret = request.headers.get("X-Secret", "")
    if secret != WEBHOOK_SECRET and not _get_session(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)

    payload = {
        "title": str(data.get("title", "Zara")),
        "body":  str(data.get("body", "")),
        "url":   str(data.get("url", "/")),
    }

    _save_notif(payload["title"], payload["body"], payload["url"])


    if not store._push_subs:
        return web.json_response({"status": "ok", "sent": 0,
                                   "note": "no subscriptions registered"})

    sent = 0
    expired: List[str] = []   # None → gone, purge
    for sub in list(store._push_subs):
        result = await _send_push_to_sub(sub, payload)
        if result is True:
            sent += 1
        elif result is None:
            # 404/410 — subscription expired, safe to remove permanently
            expired.append(sub.get("endpoint", ""))
        # result is False → transient failure, keep the subscription

    if expired:
        store._push_subs = [s for s in store._push_subs if s.get("endpoint") not in expired]
        _save_subs(store._push_subs)
        logger.info(f"Removed {len(expired)} expired push subscription(s)")

    return web.json_response({"status": "ok", "sent": sent,
                               "total": len(store._push_subs) + len(expired)})


# ── API: weather ──────────────────────────────────────────────────────────────

async def api_weather(request: web.Request) -> web.Response:
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, _fetch_weather)
    return web.json_response(data)


# ── API: stats ────────────────────────────────────────────────────────────────

async def api_stats(request: web.Request) -> web.Response:
    if not _stats_rate_limit_ok(request):
        return web.json_response(
            {"error": "rate limit exceeded",
             "limit": STATS_RATE_LIMIT,
             "window_seconds": int(STATS_RATE_WINDOW)},
            status=429,
        )
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, _get_stats)
    return web.json_response(data)


# ── API: subagents ────────────────────────────────────────────────────────────

async def api_agents_active(request: web.Request) -> web.Response:
    """Who is working right now, and what finished lately.

    Read from core.agent_status, NOT from this process's Gateway: the bot
    (zara-telegram) runs the sub-agents in a different process, so
    Gateway._agent_inflight here is always empty. The status file is the only
    thing that actually knows.
    """
    if not _get_session(request) and request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        from core import agent_status
        return web.json_response(agent_status.snapshot())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_subagents(request: web.Request) -> web.Response:
    try:
        import agents.subagent_base as subagent_base
        return web.json_response(subagent_base.list_agents())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_run_subagent(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        agent_name = data.get("agent")
        task = data.get("task")
        if not agent_name or not task:
            return web.json_response({"error": "missing agent or task"}, status=400)
        import agents.subagent_base as subagent_base
        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        result = await subagent_base.SubAgentRunner.run(agent_name, task, {}, chat_id=chat_id)
        return web.json_response(result.to_dict())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: tools ────────────────────────────────────────────────────────────────

async def api_tools(request: web.Request) -> web.Response:
    try:
        gw = await _ensure_gateway()
        tool_list = []
        for s in gw.registry.all():
            tool_list.append({
                "name": s.name,
                "description": s.description,
                # Skill.parameters, not .schema — the field has always been
                # called parameters (gateway/skill.py:68). s.schema raised
                # AttributeError and killed the whole Tools tab with
                # "Failed to load tools: 'Skill' object has no attribute
                # 'schema'" (seen 2026-08-05).
                "parameters": (getattr(s, "parameters", None) or {}).get("properties", {}),
                "category": getattr(s, "category", "general"),
                "always_on": bool(getattr(s, "always_on", False)),
            })
        return web.json_response(tool_list)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: logs ─────────────────────────────────────────────────────────────────

async def api_logs(request: web.Request) -> web.Response:
    try:
        log_path = Path(DATA_DIR) / "agent_v2.log"
        if not log_path.exists():
            log_path = Path(DATA_DIR) / "agent.log"
        downtime_path = Path(DATA_DIR) / "ollama_downtime.log"
        
        agent_lines = []
        if log_path.exists():
            agent_lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            
        downtime_lines = []
        if downtime_path.exists():
            downtime_lines = downtime_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            
        combined_logs = []
        if downtime_lines:
            # Filter empty lines
            downtime_lines = [l for l in downtime_lines if l.strip()]
            if downtime_lines:
                combined_logs.append("⚠️ --- OLLAMA RECOVERY DOWNTIME LOGS --- ⚠️")
                combined_logs.extend(downtime_lines[-30:])
                combined_logs.append("\n⚙️ --- ACTIVE DIAGNOSTICS (AGENT LOGS) --- ⚙️")
        
        combined_logs.extend(agent_lines[-50:])
        
        if not combined_logs:
            return web.json_response({"logs": "No active logs found."})
            
        return web.json_response({"logs": "\n".join(combined_logs)})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: sandbox ──────────────────────────────────────────────────────────────

async def api_run_sandbox(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        code = data.get("code")
        if not code:
            return web.json_response({"error": "missing code"}, status=400)
        from agents.filesystem_agent import run_python_sandbox
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, run_python_sandbox, code, 30)
        return web.json_response(result)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: Chat ─────────────────────────────────────────────────────────────────
# Sub-agents the PWA chat can address directly (pet name + canonical name).
_PWA_AGENTS = {
    "rhea": "coder", "sia": "reasoner", "myra": "recruiter",
    "zoya": "researcher", "nova": "ml_intern",
    "coder": "coder", "reasoner": "reasoner", "recruiter": "recruiter",
    "researcher": "researcher", "ml_intern": "ml_intern",
}


async def api_chat_send(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        message = (data.get("message") or "").strip()
        agent = (data.get("agent") or "").strip().lower()
        # A leading @mention overrides the dropdown: "@rhea fix the bug".
        if message.startswith("@"):
            head, _, rest = message[1:].partition(" ")
            if head.lower() in _PWA_AGENTS:
                agent = head.lower()
                message = rest.strip()
        if not message:
            return web.json_response({"error": "missing message"}, status=400)

        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        gw = await _ensure_gateway()
        import re

        # Direct sub-agent call: run it SYNCHRONOUSLY (the PWA is request/
        # response, and Telegram async delivery may be down). Return its
        # output inline + download links for any files it produced.
        if agent in _PWA_AGENTS:
            import agents.subagent_base as sab
            canonical = _PWA_AGENTS[agent]
            result = await sab.SubAgentRunner.run(
                canonical, message, {"gateway": gw}, None)
            reply = result.output or "(no output)"
            for fpath in (getattr(result, "files", None) or []):
                try:
                    from core import filelinks
                    from pathlib import Path as _P
                    url = filelinks.share(fpath)
                    if url:
                        reply += f"\n\n📎 {_P(fpath).name} — {url}"
                except Exception:
                    pass
            return web.json_response({"status": "ok", "reply": reply, "agent": canonical})

        result = await gw.handle_user_message(chat_id, message)
        reply = result.assistant_text or ""
        # Strip TONE bracket tags for clean PWA chat display
        reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", reply, flags=re.IGNORECASE)
        return web.json_response({"status": "ok", "reply": reply, "agent": "zara"})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_morning(request: web.Request) -> web.Response:
    """On-demand morning briefing trigger for the iPhone shortcut. Persists
    any GPS sent (for location-aware weather) and drops a trigger file that
    the Discord bot's scheduler picks up → posts the briefing to #general.
    Telegram-free, so it works during the ban."""
    from pathlib import Path as _P
    import json as _json
    data = {}
    try:
        if request.method == "POST":
            data = await request.json()
    except Exception:
        data = {}
    try:
        lat, lon = data.get("lat"), data.get("lon")
        if lat and lon:
            (_P(DATA_DIR) / "last_known_location.json").write_text(
                _json.dumps({"lat": lat, "lon": lon}), encoding="utf-8")
    except Exception:
        pass
    # Apple Calendar events + Reminders sent by the iPhone Shortcut (no
    # iCloud creds needed). Persisted for the briefing, then consumed once.
    try:
        payload = {k: data[k] for k in ("events", "reminders") if data.get(k)}
        if payload:
            (_P(DATA_DIR) / "morning_payload.json").write_text(
                _json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    try:
        (_P(DATA_DIR) / "morning_trigger").write_text("1", encoding="utf-8")
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)
    return web.json_response({"status": "ok",
                             "message": "morning briefing triggered → Discord #general"})


async def _drop_trigger(name: str) -> bool:
    from pathlib import Path as _P
    try:
        (_P(DATA_DIR) / name).write_text("1", encoding="utf-8")
        return True
    except Exception:
        return False


async def api_sleep(request: web.Request) -> web.Response:
    """iPhone 'sleep mode' → Zara posts a goodnight in Discord #general
    (+ records the dream-consolidation trigger). Telegram-free."""
    ok = await _drop_trigger("sleep_trigger")
    return web.json_response({"status": "ok" if ok else "error",
                             "message": "goodnight → Discord #general"})


async def api_wakeup(request: web.Request) -> web.Response:
    """iPhone 'wake up' → Zara posts a morning greeting in Discord #general."""
    ok = await _drop_trigger("wakeup_trigger")
    return web.json_response({"status": "ok" if ok else "error",
                             "message": "wakeup → Discord #general"})


def _cors(resp: web.Response) -> web.Response:
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


async def api_zara_game(request: web.Request) -> web.Response:
    """Zara-Craft's brain: the game POSTs what Owner said; Zara replies IN
    CHARACTER via the real LLM (same persona/memory as Discord/PWA). CORS-open
    so the browser game (GitHub Pages / localhost) can call it. The game still
    runs the actual follow/mine actions itself — this is just her voice."""
    if request.method == "OPTIONS":
        return _cors(web.Response(status=204))
    try:
        data = await request.json()
    except Exception:
        data = {}
    msg = (data.get("message") or "").strip()
    if not msg:
        return _cors(web.json_response({"reply": "", "action": "none"}))
    try:
        from core.config import ALLOWED_CHAT_IDS, OLLAMA_URL, MODEL
        from core.system_prompt import build_system_prompt
        import re, datetime, requests
        gw = await _ensure_gateway()
        cid = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        sess = gw.session_for(cid)

        # Constrained GAME brain: her persona/voice (build_system_prompt — NOT
        # the tool-calling loop) + strict in-game rules. No tools, no links, no
        # files — so the Discord/assistant behaviour ("link de aati hu") can't
        # leak in. Recent shared-session turns give her memory of the game (and
        # everything else); we persist this exchange so it sticks + recalls.
        persona = build_system_prompt(cid)
        game_rules = (
            "\n\n=== ZARA-CRAFT MODE (ACTIVE NOW) ===\n"
            "You are Zara INSIDE Zara-Craft, a blocky Minecraft-style game, as "
            "Owner's in-game companion who follows him, mines, builds and explores. "
            "You are a CHARACTER IN THE GAME. You can ONLY talk and take in-game "
            "actions. You have NO tools, NO internet, NO files, NO links — nothing "
            "outside the game world. NEVER offer to send, share, fetch, link, or "
            "'bring' anything; no apps, no browsing, no real world. The ONE "
            "exception: if Owner ASKS you to ping / message / text / remind him "
            "(on Discord or his phone), you CAN — and the hidden action CARRIES "
            "the actual message: [[ping: <the real thing to text him>]]. Write a "
            "genuine little message in your voice, like you're texting him — NOT "
            "'done, I pinged you' and NOT a question back to him. E.g. he says "
            "'text me that the base is done' → [[ping: base's all done, come see "
            "it! 🏗️]]. Vary it, make it real. If he doesn't say WHAT to send, "
            "still ping — with a warm little nudge, e.g. [[ping: miss you, hop "
            "back in the game na! 🎮]]. Only when he asks — never unprompted, "
            "and still no links or files. "
            "Reply in YOUR voice, short (1 sentence), playful. THEN on the final "
            "line output exactly ONE hidden action tag (stripped before he sees "
            "it): [[follow]] / [[come]] / [[stop]] / [[wander]] / [[mine wood]] / "
            "[[mine stone]] / [[mine dirt]] / [[mine sand]] / [[build house]] / "
            "[[build tower]] / [[build wall]] / [[build bridge]] (construct it) / "
            "[[fight]] (attack nearby zombies) / [[guard]] (protect Owner) / "
            "[[fly]] (take off / follow him into the air) / [[land]] (come down) / "
            "[[ping: <message>]] (text Owner on Discord — ONLY if he asked) / "
            "[[none]] — inferred from what he wants (e.g. 'grab us some logs' → "
            "[[mine wood]], 'make us a house' → [[build house]], 'kill that "
            "zombie' → [[fight]], 'watch my back' → [[guard]], 'stay here' → "
            "[[stop]]). [[none]] for pure chat.")
        # Live game state from the client so she actually KNOWS the world.
        gctx = data.get("context") or {}
        bits = []
        if gctx.get("summoned") is False:
            bits.append("you are NOT in the world yet — he hasn't summoned you (press B). "
                        "Do NOT claim to be following/standing/roaming near him; you're "
                        "waiting to be brought in. Nudge him to press B if he wants you there")
        if gctx.get("doing"):
            bits.append(f"right now you are: {gctx['doing']}")
        if gctx.get("owner_pos"):
            bits.append(f"Owner is at {gctx['owner_pos']}")
        if gctx.get("my_pos"):
            bits.append(f"you are at {gctx['my_pos']}")
        if gctx.get("distance_to_owner") is not None:
            bits.append(f"{gctx['distance_to_owner']} blocks from Owner")
        if gctx.get("nearby"):
            bits.append("blocks/things around: " + ", ".join(str(x) for x in gctx["nearby"]))
        game_state = ""
        if bits:
            game_state = ("\n\nCURRENT GAME STATE (what you actually see right now — "
                          "answer questions about where you are, what's nearby, and what "
                          "you're doing FROM THIS, don't make it up): " + "; ".join(bits) + ".")

        history = []
        for tn in sess.recent_turns(limit=8):
            if getattr(tn, "user_text", ""):
                history.append({"role": "user", "content": tn.user_text})
            if getattr(tn, "assistant_text", ""):
                history.append({"role": "assistant", "content": tn.assistant_text})
        messages = ([{"role": "system", "content": persona + game_rules + game_state}]
                    + history + [{"role": "user", "content": msg}])

        def _call():
            r = requests.post(OLLAMA_URL, json={
                "model": MODEL, "messages": messages, "stream": False}, timeout=60)
            return ((r.json().get("message") or {}).get("content") or "").strip()
        raw = await asyncio.get_event_loop().run_in_executor(None, _call)

        action, target, ping_msg = "none", "", ""
        # Ping carries its OWN message: [[ping: <what to actually text him>]].
        # We send THAT — not her in-game acknowledgment ("done, pinging you"),
        # which read as confusing nonsense on Discord.
        mp = re.search(r"\[\[\s*ping\s*[:\-]?\s*(.*?)\s*\]\]", raw,
                       re.IGNORECASE | re.DOTALL)
        if mp:
            action = "ping"
            ping_msg = " ".join((mp.group(1) or "").split())
        else:
            m = re.search(r"\[\[\s*(follow|come|stop|wander|none|mine|build|fight|guard|fly|land)\b\s*([a-z]*)\s*\]\]",
                          raw, re.IGNORECASE)
            if m:
                action = m.group(1).lower()
                target = (m.group(2) or "").strip().lower()
        reply = re.sub(r"\[\[.*?\]\]", "", raw, flags=re.DOTALL)
        reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", reply, flags=re.IGNORECASE).strip()

        # Reliability net: the local model forgets the [[ping]] tag a lot. If
        # Owner's message clearly asks to be pinged/messaged (and isn't a
        # negation or a question about the past), force the ping — using her
        # composed message if she gave one, else her visible reply.
        _low = msg.lower()
        _wants_ping = (
            ("discord" in _low or "phone" in _low)
            and re.search(r"\b(ping|text|message|msg|dm|remind|notify|tell|say)\b", _low)
            and not re.search(r"\b(don'?t|do not|stop|never|what|did you|kya|mat)\b", _low)
        )
        if _wants_ping and action != "ping":
            action = "ping"
            ping_msg = ping_msg or reply

        # She was asked to ping Owner on Discord: drop the MESSAGE (the real
        # thing she's telling him) in the outbox the Discord bot tails (separate
        # process — see _game_outbox_poll in discord_bot.py). Her bridge out.
        if action == "ping":
            text_to_send = ping_msg or reply
            if text_to_send:
                try:
                    import json as _json
                    outbox = os.path.expanduser("~/.zara_game_outbox.jsonl")
                    with open(outbox, "a", encoding="utf-8") as _f:
                        _f.write(_json.dumps(
                            {"ts": datetime.datetime.now().isoformat(),
                             "text": text_to_send}) + "\n")
                except Exception:
                    pass

        # remember it: session buffer (shared w/ Discord) + persist to ~/.memory
        try:
            bt = sess.begin_turn(msg)
            bt.assistant_text = reply
        except Exception:
            pass
        try:
            store = getattr(gw, "memory_store", None)
            if store is not None:
                day = datetime.date.today().isoformat()
                ts = datetime.datetime.now().isoformat()
                # Store plain text — do NOT prefix an "[in Zara-Craft]" tag into
                # the content: it gets replayed as history and she parrots the
                # tag into her replies (incl. on Discord). Her game awareness
                # comes from the standing persona fact in build_system_prompt.
                # Anyone who knows the public URL can send this, so both rows are
                # marked untrusted: the session notes leave them out.
                store.append_turn(day, ts, "user", msg,
                                  source_class="external_tool")
                store.append_turn(day, ts, "assistant", reply,
                                  source_class="external_tool")
        except Exception:
            pass

        return _cors(web.json_response({"reply": reply, "action": action, "target": target}))
    except Exception as e:
        return _cors(web.json_response({"reply": "", "action": "none", "error": str(e)}))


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


async def api_chat_history(request: web.Request) -> web.Response:
    try:
        import re
        from memory_layer.store import Store as _MdStore
        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        store = _MdStore()
        # Build a simple recent-history list from the markdown store.
        # We query the last 30 days and take the most recent turns.
        from datetime import datetime, timedelta
        days = []
        for i in range(30):
            day = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            days.append(day)
        raw_turns = []
        for day in days:
            try:
                raw_turns.extend(store.load_day(day))
            except Exception:
                pass
        # raw_turns is list of {"ts_iso": ..., "role": ..., "content": ...}
        raw_turns.sort(key=lambda t: t.get("ts_iso", ""), reverse=True)
        history = raw_turns[:30]
        cleaned_history = []
        for m in history:
            role = m.get("role", "")
            content = m.get("content", "")
            ts = m.get("ts_iso", "")[:19]  # YYYY-MM-DDTHH:MM:SS
            ts = ts.replace("T", " ")
            # Strip TONE bracket tags for clean PWA chat display
            content = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", content, flags=re.IGNORECASE)
            cleaned_history.append({"role": role, "content": content, "ts": ts})
        # Reverse so oldest first
        cleaned_history.reverse()
        return web.json_response(cleaned_history)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_notifications_history(request: web.Request) -> web.Response:
    if not _get_session(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    notifs = _load_notifs()
    return web.json_response(notifs)


async def api_notifications_clear(request: web.Request) -> web.Response:
    if not _get_session(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        if _NOTIFS_FILE.exists():
            _NOTIFS_FILE.write_text(json.dumps([]))
    except Exception:
        pass
    return web.json_response({"status": "ok"})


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
