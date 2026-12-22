"""Environment settings and data paths for the PWA server."""

import logging
import os
from pathlib import Path


logger = logging.getLogger("zara_server")

# ── Configuration ─────────────────────────────────────────────────────────────
ZARA_PORT       = int(os.environ.get("ZARA_PORT",       "8090"))
ZARA_PASSWORD   = os.environ.get("ZARA_PASSWORD",       "owner2024")
WEBHOOK_SECRET  = os.environ.get("WEBHOOK_SECRET",      "change-me")
# Separate secret used by the iOS widget (Scriptable) to compute an HMAC
# signature. Never sent over the wire — only the resulting signature is.
# Both share the same env-var pattern so a single rotation script handles both.
WIDGET_HMAC_SECRET = os.environ.get("WIDGET_HMAC_SECRET",
                                    "widget_owner_morning_2024_hmac")
# /api/stats: max 60 requests / 60 seconds per client IP.
STATS_RATE_LIMIT = 60
STATS_RATE_WINDOW = 60.0   # seconds
DATA_DIR        = os.environ.get("AGENT_DATA_DIR",
                    "/data/data/com.termux/files/home/.agent_data")
ZARA_PUBLIC_URL = os.environ.get("ZARA_PUBLIC_URL",     "https://example.com")
WEATHER_LAT     = float(os.environ.get("WEATHER_LAT",   "12.97"))
WEATHER_LON     = float(os.environ.get("WEATHER_LON",   "77.59"))
SESSION_TTL     = 86400 * 7          # 7 days
NASA_API_KEY    = os.environ.get("NASA_API_KEY",        "DEMO_KEY")

_DATA_PATH  = Path(DATA_DIR)
_VAPID_FILE = _DATA_PATH / "vapid_keys.json"
_SUBS_FILE  = _DATA_PATH / "push_subscriptions.json"
_MODE_FILE  = _DATA_PATH / "zara_mode.json"
_NOTIFS_FILE = _DATA_PATH / "notifications_history.json"

_DATA_PATH.mkdir(parents=True, exist_ok=True)
try:
    (_DATA_PATH / "ollama_downtime.log").touch(exist_ok=True)
except Exception:
    pass
