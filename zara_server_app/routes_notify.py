"""Routes: mode, Web Push, notification history, weather and stats."""

import asyncio
import json
from zara_server_app.config import (
    STATS_RATE_LIMIT,
    STATS_RATE_WINDOW,
    WEBHOOK_SECRET,
    _NOTIFS_FILE,
    logger,
)
from zara_server_app.data import _fetch_weather, _get_stats
from zara_server_app.auth import _get_session, _stats_rate_limit_ok
from zara_server_app.store import (
    _load_notifs,
    _mode_state,
    _save_mode,
    _save_notif,
    _save_subs,
)
from zara_server_app.push import _send_push_to_sub
from zara_server_app import push, store
from aiohttp import web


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
