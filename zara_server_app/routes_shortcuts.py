"""Routes: morning, sleep and wake-up shortcuts."""

from zara_server_app.config import DATA_DIR
from aiohttp import web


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
