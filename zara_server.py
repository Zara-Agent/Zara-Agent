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

logger = logging.getLogger(__name__)

# ── lazy gateway singleton (v2 path) ──────────────────────────────────────────
# The PWA chat used to instantiate core.android_agent.AndroidAgent per request.
# That path is deprecated; we route through the v2 Gateway instead.
_gw = None

def _get_gateway():
    global _gw
    if _gw is None:
        from gateway.gateway import Gateway
        _gw = Gateway.from_config()
    return _gw


_agents_loaded = False


def _load_subagents():
    """Import the sub-agent modules so they self-register into
    subagent_base._AGENT_REGISTRY. main_v2 imports these at startup; the
    PWA process must do it too or '@rhea/@sia/…' returns 'agent not found'."""
    global _agents_loaded
    if _agents_loaded:
        return
    for mod in ("agents.coding_agent", "agents.reasoning_agent",
                "agents.researcher_agent", "agents.ml_intern_agent",
                "agents.hiring_agent"):
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"could not import {mod} for PWA agents: {e}")
    _agents_loaded = True


async def _build_pwa_gateway():
    """Build a FULLY memory-wired Gateway for the PWA — the SAME Zara the
    Telegram bot runs: persona (build_system_prompt), per-day markdown
    memory + semantic recall, bootstrap memory (who Owner is), and the
    write-gate. Without this the PWA was a blank-slate bot with no history
    or persona. Mirrors main_v2._build_gateway, minus the Telegram-only
    tools (which need a live TelegramClient and don't apply to the web).
    All memory pieces are None-safe."""
    from gateway.gateway import Gateway, GatewayConfig
    from gateway.agent_loop import round_budget, ollama_llm
    from core.config import MODEL, OLLAMA_URL, DATA_DIR as _DD
    from core.system_prompt import build_system_prompt

    cfg = GatewayConfig(
        # 2026-07-30: bumped 16384 -> 65536, same fix as main_v2.py.
        model=MODEL, temperature=0.7, num_ctx=65536,
        # 6 was the live cap everywhere; the loop's own default
        # (8) was never reached. She ran out mid-run_agent on
        # 2026-08-18 and reported budget exhaustion instead of
        # delegating. Env-tunable now — see round_budget().
        max_tool_rounds=round_budget("ZARA_MAX_TOOL_ROUNDS", 12),
        owner="Owner", persona=build_system_prompt,
        data_dir=Path(_DD), ollama_url=OLLAMA_URL,
    )
    llm = await ollama_llm(cfg.ollama_url)

    memory = None
    try:
        from core.conversation_memory import ConversationMemory
        memory = ConversationMemory()
    except Exception as e:
        logger.warning(f"PWA: ConversationMemory unavailable: {e}")

    memory_store = None
    bootstrap_store = None
    write_gates: dict = {}
    try:
        from memory_layer.store import Store
        memory_store = Store()
        try:
            from memory_layer.semantic import SemanticIndex
            memory_store.semantic = SemanticIndex(
                memory_store.base_dir, ollama_url=OLLAMA_URL)
            memory_store.on_append = memory_store.semantic.embed_turn_bg
        except Exception as e:
            logger.warning(f"PWA: semantic index unavailable: {e}")
    except Exception as e:
        logger.warning(f"PWA: memory store unavailable: {e}")
    try:
        from memory_layer.bootstrap import BootstrapStore
        bootstrap_store = BootstrapStore()
    except Exception as e:
        logger.warning(f"PWA: bootstrap store unavailable: {e}")

    gw = Gateway(cfg, llm, memory=memory, memory_store=memory_store,
                 bootstrap_store=bootstrap_store, write_gates=write_gates)
    try:
        from gateway.gateway import register_web_skills
        register_web_skills(gw)
    except Exception as e:
        logger.warning(f"PWA: register_web_skills failed: {e}")
    return gw


async def _ensure_gateway():
    """Build the memory-wired PWA Gateway once (inside the running loop —
    the sync _get_gateway's run_until_complete throws 'event loop is already
    running' mid-request). Falls back to the bare async factory if the full
    build fails, so chat still works."""
    global _gw
    if _gw is None:
        try:
            _gw = await _build_pwa_gateway()
            logger.info("PWA: full memory-wired gateway built")
        except Exception as e:
            logger.warning(f"PWA: full gateway build failed ({e}); using bare gateway")
            from gateway.gateway import Gateway
            _gw = await Gateway.from_config_async()
    _load_subagents()
    return _gw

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
_stats_hits: Dict[str, "deque[float]"] = defaultdict(deque)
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

def _load_notifs() -> List[Dict]:
    try:
        if _NOTIFS_FILE.exists():
            return json.loads(_NOTIFS_FILE.read_text())
    except Exception:
        pass
    return []

def _save_notif(title: str, body: str, url: str) -> None:
    try:
        notifs = _load_notifs()
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        notifs.insert(0, {
            "title": title,
            "body": body,
            "url": url,
            "ts": timestamp
        })
        notifs = notifs[:100]
        _NOTIFS_FILE.write_text(json.dumps(notifs))
    except Exception as e:
        logger.warning(f"Could not save notification: {e}")

_DATA_PATH.mkdir(parents=True, exist_ok=True)
try:
    (_DATA_PATH / "ollama_downtime.log").touch(exist_ok=True)
except Exception:
    pass

# ── In-memory state ───────────────────────────────────────────────────────────
_mode_state:    Dict        = {"mode": "friday"}
_sessions:      Dict        = {}   # token → expires_ts
_push_subs:     List[Dict]  = []   # Web Push subscriptions
_weather_cache: Dict        = {"ts": 0.0, "data": {}}
_apod_cache:    Dict        = {"ts": 0.0, "url": "", "title": "", "date": ""}
_vapid_private: Optional[str] = None
_vapid_public:  Optional[str] = None

# Paths that bypass the session-auth middleware
_NO_AUTH = frozenset({
    "/sw.js", "/manifest.json", "/login", "/ping",
    "/fonts.css",
    "/api/mode", "/api/push/send", "/api/push/vapid-public-key",
    "/api/push/subscribe",
    "/icon-192.png", "/icon-512.png", "/favicon.ico",
    "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png",
    "/apple-touch-icon-120x120.png", "/apple-touch-icon-120x120-precomposed.png",
})


# ── Mode persistence ──────────────────────────────────────────────────────────

def _load_mode() -> None:
    global _mode_state
    try:
        if _MODE_FILE.exists():
            _mode_state.update(json.loads(_MODE_FILE.read_text()))
    except Exception:
        pass


def _save_mode() -> None:
    try:
        _MODE_FILE.write_text(json.dumps(_mode_state))
    except Exception as e:
        logger.warning(f"Could not save mode: {e}")


# ── Push subscription persistence ─────────────────────────────────────────────

def _load_subs() -> List[Dict]:
    try:
        if _SUBS_FILE.exists():
            return json.loads(_SUBS_FILE.read_text())
    except Exception:
        pass
    return []


def _save_subs(subs: List[Dict]) -> None:
    try:
        _SUBS_FILE.write_text(json.dumps(subs))
    except Exception as e:
        logger.warning(f"Could not save subs: {e}")


# ── VAPID keys ────────────────────────────────────────────────────────────────

def _init_vapid() -> None:
    """
    Load or generate VAPID key pair.
    Keys are stored as raw base64url-encoded bytes (no PEM):
      private key  = 32-byte EC scalar
      public key   = 65-byte uncompressed EC point (0x04 prefix)
    Apple Web Push requires the 'aud' claim set to the push endpoint origin,
    not a hardcoded value — handled in _send_push_to_sub().
    """
    global _vapid_private, _vapid_public

    if _VAPID_FILE.exists():
        try:
            data = json.loads(_VAPID_FILE.read_text())
            _vapid_private = data["private"]
            _vapid_public  = data["public"]
            logger.info("VAPID keys loaded from disk")
            return
        except Exception:
            pass

    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.backends import default_backend

        priv = ec.generate_private_key(ec.SECP256R1(), default_backend())
        priv_int   = priv.private_numbers().private_value
        priv_bytes = priv_int.to_bytes(32, "big")
        pub_nums   = priv.public_key().public_numbers()
        pub_bytes  = b"\x04" + pub_nums.x.to_bytes(32, "big") + pub_nums.y.to_bytes(32, "big")

        _vapid_private = base64.urlsafe_b64encode(priv_bytes).rstrip(b"=").decode()
        _vapid_public  = base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode()

        _VAPID_FILE.write_text(json.dumps({
            "private": _vapid_private,
            "public":  _vapid_public,
        }))
        logger.info("Generated new VAPID key pair")
    except ImportError:
        logger.warning("cryptography not installed — VAPID unavailable. pip install cryptography")
    except Exception as e:
        logger.error(f"VAPID key generation failed: {e}")


# ── Push sender ───────────────────────────────────────────────────────────────

def _vapid_private_pem() -> Optional[str]:
    """
    Convert raw base64url private key scalar → PKCS8 PEM.
    pywebpush requires PKCS8 (-----BEGIN PRIVATE KEY-----), not SEC1.
    """
    if not _vapid_private:
        return None
    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PrivateFormat, NoEncryption,
        )
        from cryptography.hazmat.backends import default_backend

        padded   = _vapid_private + "=" * (-len(_vapid_private) % 4)
        priv_int = int.from_bytes(base64.urlsafe_b64decode(padded), "big")
        priv_key = ec.derive_private_key(priv_int, ec.SECP256R1(), default_backend())
        # PKCS8 = "BEGIN PRIVATE KEY" — what pywebpush/cryptography expects
        return priv_key.private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()
        ).decode()
    except Exception as e:
        logger.error(f"VAPID PEM conversion failed: {e}")
        return None


async def _send_push_to_sub(sub: Dict, payload: Dict) -> Optional[bool]:
    """
    Send a Web Push via pywebpush webpush() using a temp PEM file.
    Writing to a tempfile sidesteps all in-memory key format issues.

    Returns:
        True  — delivered
        False — transient failure (keep sub)
        None  — 404/410 expired (delete sub)
    """
    if not _vapid_private or not _vapid_public:
        return False

    endpoint  = sub.get("endpoint", "")
    parsed    = urlparse(endpoint)
    aud       = f"{parsed.scheme}://{parsed.netloc}"
    admin_sub = f"mailto:admin@{urlparse(ZARA_PUBLIC_URL).netloc}"

    try:
        import tempfile
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PrivateFormat, NoEncryption,
        )
        from cryptography.hazmat.backends import default_backend
        from pywebpush import webpush, WebPushException

        # Build PKCS8 PEM and write to temp file — pywebpush file path API
        # is the most reliable way to pass the key across pywebpush versions
        padded   = _vapid_private + "=" * (-len(_vapid_private) % 4)
        priv_int = int.from_bytes(base64.urlsafe_b64decode(padded), "big")
        priv_key = ec.derive_private_key(priv_int, ec.SECP256R1(), default_backend())
        pem_bytes = priv_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())

        with tempfile.NamedTemporaryFile(suffix=".pem", delete=False) as tf:
            tf.write(pem_bytes)
            pem_path = tf.name

        try:
            webpush(
                subscription_info  = sub,
                data               = json.dumps(payload),
                vapid_private_key  = pem_path,
                vapid_claims       = {"sub": admin_sub, "aud": aud},
                ttl                = 86400,
                timeout            = 8,
            )
            return True
        finally:
            try:
                os.unlink(pem_path)
            except Exception:
                pass

    except ImportError:
        logger.warning("pywebpush not installed — pip install pywebpush")
        return False
    except Exception as e:
        resp   = getattr(e, "response", None)
        status = getattr(resp, "status_code", None) if resp is not None else None
        body   = ""
        try:
            body = resp.text[:400] if resp is not None else ""
        except Exception:
            pass
        logger.error(
            f"Push FAILED | status={status} | endpoint={endpoint[:60]}\n"
            f"  error: {e} | body: {body} | aud: {aud}"
        )
        if status in (404, 410):
            return None
        return False

# ── NASA APOD (Astronomy Picture of the Day) ──────────────────────────────────

def _fetch_apod() -> Dict:
    """Fetches NASA's Astronomy Picture of the Day. Cached for 6 hours."""
    now = time.time()
    if now - _apod_cache["ts"] < 21600 and _apod_cache["url"]:
        return _apod_cache
    try:
        url = "https://api.nasa.gov/planetary/apod?api_key=" + NASA_API_KEY
        r = requests.get(url, timeout=10)
        data = r.json()
        media_type = data.get("media_type", "")
        img_url = ""
        if media_type == "image":
            # prefer HD if available and reasonable size
            img_url = data.get("hdurl") or data.get("url", "")
        elif media_type == "video":
            # For videos (YouTube), use the thumbnail from the URL if possible
            img_url = data.get("thumbnail_url") or ""
        title = data.get("title", "NASA APOD")
        date  = data.get("date", "")
        _apod_cache["ts"]    = now
        _apod_cache["url"]   = img_url
        _apod_cache["title"] = title
        _apod_cache["date"]  = date
        logger.info(f"NASA APOD fetched: {title} ({date})")
    except Exception as e:
        logger.warning(f"NASA APOD fetch error: {e}")
    return _apod_cache


# ── Weather (Open-Meteo, no key required) ─────────────────────────────────────

_WMO_ICONS = {
    0: "☀️", 1: "🌤️", 2: "⛅", 3: "☁️",
    45: "🌫️", 48: "🌫️",
    51: "🌦️", 53: "🌦️", 55: "🌧️",
    61: "🌧️", 63: "🌧️", 65: "🌧️",
    71: "❄️", 73: "❄️", 75: "❄️",
    80: "🌦️", 81: "🌦️", 82: "⛈️",
    95: "⛈️", 96: "⛈️", 99: "⛈️",
}
_WMO_DESCS = {
    0: "Clear sky", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Icy fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Heavy showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm + hail", 99: "Heavy thunderstorm",
}


def _fetch_weather() -> Dict:
    now = time.time()
    
    # Dynamically resolve coordinates from last known morning location if available
    lat, lon = WEATHER_LAT, WEATHER_LON
    try:
        from pathlib import Path
        import json
        loc_file = Path(DATA_DIR) / "last_known_location.json"
        if loc_file.exists():
            loc_data = json.loads(loc_file.read_text())
            if loc_data.get("lat") and loc_data.get("lon"):
                lat = float(loc_data["lat"])
                lon = float(loc_data["lon"])
    except Exception:
        pass

    # Bypass 15-min cache if location coordinates changed
    cached_lat = _weather_cache.get("lat")
    cached_lon = _weather_cache.get("lon")
    if (now - _weather_cache["ts"] < 900 and 
        _weather_cache["data"] and 
        cached_lat == lat and 
        cached_lon == lon):
        return _weather_cache["data"]
        
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current_weather=true"
            "&hourly=apparent_temperature,precipitation_probability"
            "&timezone=Asia%2FKolkata&forecast_days=1"
        )
        r   = requests.get(url, timeout=8)
        raw = r.json()
        cw  = raw.get("current_weather", {})
        wc  = int(cw.get("weathercode", 0))
        data = {
            "temp":      cw.get("temperature", "?"),
            "windspeed": cw.get("windspeed",   "?"),
            "icon":      _WMO_ICONS.get(wc, "🌡️"),
            "desc":      _WMO_DESCS.get(wc, "Mixed conditions"),
            "code":      wc,
        }
        _weather_cache["ts"]   = now
        _weather_cache["data"] = data
        _weather_cache["lat"]  = lat
        _weather_cache["lon"]  = lon
        return data
    except Exception as e:
        logger.warning(f"Weather fetch error: {e}")
        return _weather_cache.get("data") or {"temp": "?", "icon": "🌡️", "desc": "Unavailable"}


# ── System stats ──────────────────────────────────────────────────────────────

def _get_stats() -> Dict:
    stats: Dict = {}

    # CPU load via /proc/stat delta calculation
    try:
        with open("/proc/stat", "r") as f:
            fields = [float(col) for col in f.readline().strip().split()[1:]]
        idle = fields[3]
        total = sum(fields)
        time.sleep(0.05)
        with open("/proc/stat", "r") as f:
            fields2 = [float(col) for col in f.readline().strip().split()[1:]]
        idle2 = fields2[3]
        total2 = sum(fields2)
        idle_delta = idle2 - idle
        total_delta = total2 - total
        if total_delta > 0:
            cpu_pct = round((1 - idle_delta / total_delta) * 100)
            stats["cpu"] = f"{cpu_pct}%"
            stats["cpu_pct"] = cpu_pct
    except Exception:
        pass

    # Battery via termux-api
    try:
        r = subprocess.run(
            "termux-battery-status", capture_output=True, text=True, timeout=4
        )
        if r.returncode == 0 and r.stdout.strip():
            b = json.loads(r.stdout)
            pct = b.get("percentage", 0)
            stats["battery"]     = f"{pct}% ({b.get('status', '?')})"
            stats["battery_pct"] = pct
    except Exception:
        pass

    # Memory via /proc/meminfo
    try:
        r = subprocess.run(
            "cat /proc/meminfo", shell=True, capture_output=True, text=True, timeout=3
        )
        lines = {}
        for line in r.stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                lines[k.strip()] = v.strip()
        total = int(lines.get("MemTotal", "0 kB").split()[0])
        avail = int(lines.get("MemAvailable", "0 kB").split()[0])
        if total > 0:
            used = total - avail
            pct  = round(used / total * 100)
            stats["memory"]     = f"{used // 1024} / {total // 1024} MB ({pct}%)"
            stats["memory_pct"] = pct
    except Exception:
        pass

    # Storage via df /data/data/com.termux/files/home
    try:
        r = subprocess.run(
            "df -h /data/data/com.termux/files/home | tail -1", shell=True, capture_output=True, text=True, timeout=4
        )
        parts = r.stdout.split()
        if len(parts) >= 5:
            stats["storage"] = f"{parts[2]} / {parts[1]} ({parts[4]} used)"
            try:
                stats["storage_pct"] = int(parts[4].replace("%", ""))
            except Exception:
                stats["storage_pct"] = 0
    except Exception:
        pass

    # Ollama LLM Service check
    try:
        from core.config import OLLAMA_URL
        # Quick health ping
        base_url = OLLAMA_URL.replace("/api/chat", "")
        r = requests.get(base_url, timeout=1.5)
        if r.status_code == 200:
            stats["ollama"] = "Online"
            stats["ollama_ok"] = True
        else:
            stats["ollama"] = "Offline"
            stats["ollama_ok"] = False
    except Exception:
        stats["ollama"] = "Offline"
        stats["ollama_ok"] = False

    # Uptime
    try:
        r = subprocess.run("uptime -p", capture_output=True, text=True, timeout=3)
        if r.stdout.strip():
            stats["uptime"] = r.stdout.strip()
    except Exception:
        pass

    stats["mode"] = _mode_state.get("mode", "friday")
    try:
        import core.config as config
        stats["voice"] = "ON" if config.VOICE_REPLY else "OFF"
    except Exception:
        stats["voice"] = "OFF"
    # NASA APOD
    try:
        apod = _fetch_apod()
        if apod.get("url"):
            stats["apod_url"]   = apod["url"]
            stats["apod_title"] = apod.get("title", "")
            stats["apod_date"]  = apod.get("date", "")
    except Exception:
        pass
    stats["time"] = datetime.now().strftime("%H:%M:%S")
    return stats


# ── Session helpers ───────────────────────────────────────────────────────────

def _new_session() -> str:
    token = secrets.token_hex(32)
    _sessions[token] = time.time() + SESSION_TTL
    return token


def _valid_session(token: Optional[str]) -> bool:
    if not token:
        return False
    exp = _sessions.get(token, 0)
    if not exp:
        return False
    if time.time() > exp:
        _sessions.pop(token, None)
        return False
    return True


def _get_session(request: web.Request) -> Optional[str]:
    token = request.cookies.get("zara_session")
    return token if _valid_session(token) else None


# ── Auth helpers ──────────────────────────────────────────────────────────────

# Max clock skew (seconds) accepted on the widget's signed timestamp.
# Outside this window the signature is rejected. Protects against replays.
_WIDGET_SIG_TS_TOLERANCE = 300


def _widget_signature_valid(request: web.Request) -> bool:
    """Verify an HMAC-signed request from the iOS Scriptable widget.

    Required headers:
      X-Signature: hex(hmac_sha256(WIDGET_HMAC_SECRET, "<ts>:<path>"))
      X-Timestamp: unix-seconds, |now - ts| <= _WIDGET_SIG_TS_TOLERANCE

    The secret never leaves the server. The scriptable snippet computes the
    same signature on its side. If the secret rotates, only the snippet
    needs to be re-pasted; the wire format is unchanged.
    """
    sig = request.headers.get("X-Signature", "").strip().lower()
    ts_raw = request.headers.get("X-Timestamp", "").strip()
    if not sig or not ts_raw:
        return False
    try:
        ts = float(ts_raw)
    except ValueError:
        return False
    if abs(time.time() - ts) > _WIDGET_SIG_TS_TOLERANCE:
        return False
    expected = hmac.new(
        WIDGET_HMAC_SECRET.encode(),
        f"{int(ts)}:{request.path}".encode(),
        hashlib.sha256,
    ).hexdigest()
    # Constant-time compare — small strings, but defense in depth.
    return hmac.compare_digest(sig, expected)


def _stats_rate_limit_ok(request: web.Request) -> bool:
    """Sliding-window rate limit for /api/stats. Returns False when the
    caller is over the limit; in that case the caller should be 429'd.
    Tracks per-IP. Headers (X-Forwarded-For) are honored if present so
    the tunnel source IP doesn't burn the budget."""
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        client_ip = xff.split(",")[0].strip()
    else:
        peer = request.remote or ""
        client_ip = peer.split(":")[0] if peer else "unknown"
    now = time.monotonic()
    hits = _stats_hits[client_ip]
    # Drop entries outside the window.
    while hits and (now - hits[0]) > STATS_RATE_WINDOW:
        hits.popleft()
    if len(hits) >= STATS_RATE_LIMIT:
        return False
    hits.append(now)
    return True


# ── Auth middleware ───────────────────────────────────────────────────────────

@web.middleware
async def auth_middleware(request: web.Request, handler):
    path = request.path
    # Service worker and PWA files MUST be served without auth redirect —
    # browsers fetch them unauthenticated; a redirect breaks SW registration.
    # /fonts.css is an exact entry in _NO_AUTH; the woff2 files it points at
    # need the prefix, and without them the login page renders in a fallback
    # font because every font request is answered with a redirect to /login.
    if path in _NO_AUTH or path.startswith("/icon") or path.startswith("/fonts/"):
        return await handler(request)
    if path in ("/api/morning", "/api/sleep", "/api/wakeup", "/api/zara-game"):
        return await handler(request)  # iPhone shortcuts + game brain (own check)
    # Download links: the unguessable token in the URL IS the secret, so a
    # tapped /dl/<token> link works without a dashboard login cookie. The
    # handler validates the token + expiry and refuses sensitive paths.
    if path.startswith("/dl/") or path.startswith("/p/"):
        return await handler(request)
    # Session cookie (dashboard) — the dashboard embeds no secret.
    if _get_session(request):
        return await handler(request)
    # Header secret (agent / webhook callers).
    if hmac.compare_digest(request.headers.get("X-Secret", ""), WEBHOOK_SECRET):
        return await handler(request)
    # HMAC signature (iOS widget).
    if _widget_signature_valid(request):
        return await handler(request)
    if path.startswith("/api/"):
        return web.json_response({"error": "unauthorized"}, status=401)
    raise web.HTTPFound("/login")


# ── HTML: Login page ──────────────────────────────────────────────────────────

_LOGIN_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zara · Unlock</title>
<link href="/fonts.css" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body {
  background: #000000;
  background-image: radial-gradient(circle, #1c1c1e 1px, transparent 1px);
  background-size: 24px 24px;
  color: #ffffff;
  font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 100vh;
  padding: 20px;
}
@keyframes slideUp {
  from { opacity: 0; transform: translateY(16px); }
  to { opacity: 1; transform: translateY(0); }
}
.card {
  background: #09090b;
  border: 1px solid #27272a;
  border-radius: 16px;
  padding: 48px 36px;
  width: 100%;
  max-width: 360px;
  text-align: center;
  box-shadow: 0 24px 48px rgba(0, 0, 0, 0.8), 0 0 1px rgba(255, 255, 255, 0.15);
  animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}
@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
@keyframes spin-counter {
  from { transform: rotate(360deg); }
  to { transform: rotate(0deg); }
}
.ai-core-container {
  display: flex;
  justify-content: center;
  margin-bottom: 24px;
}
.spin {
  transform-origin: 32px 32px;
  animation: spin 8s linear infinite;
}
.spin-counter {
  transform-origin: 32px 32px;
  animation: spin-counter 12s linear infinite;
}
h1 {
  font-size: 1.8rem;
  font-weight: 600;
  color: #ffffff;
  margin-bottom: 4px;
  letter-spacing: -0.02em;
}
p {
  color: #71717a;
  font-size: 0.88rem;
  margin-bottom: 32px;
}
form {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
input {
  width: 100%;
  height: 48px;
  padding: 0 16px;
  background: #000000;
  border: 1px solid #27272a;
  border-radius: 8px;
  color: #ffffff;
  font-size: 1rem;
  font-family: inherit;
  outline: none;
  transition: all 0.25s ease;
  text-align: center;
}
input:focus {
  border-color: #ffffff;
  box-shadow: 0 0 12px rgba(255, 255, 255, 0.1);
}
button {
  width: 100%;
  height: 48px;
  background: #ffffff;
  color: #000000;
  border: none;
  border-radius: 8px;
  font-size: 1rem;
  font-weight: 600;
  font-family: inherit;
  cursor: pointer;
  transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  -webkit-tap-highlight-color: transparent;
}
button:hover, button:focus {
  background: #e4e4e7;
  transform: scale(1.02);
  box-shadow: 0 8px 24px rgba(255, 255, 255, 0.1);
}
button:active {
  transform: scale(0.98);
}
.error {
  background: #180c0c;
  border: 1px solid #7f1d1d;
  color: #fca5a5;
  padding: 12px 16px;
  border-radius: 8px;
  margin-bottom: 20px;
  font-size: 0.85rem;
  text-align: center;
  animation: slideUp 0.3s ease;
}
</style>
</head>
<body>
<div class="card">
  <div class="ai-core-container">
    <svg viewBox="0 0 64 64" width="64" height="64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="28" stroke="#27272a" stroke-width="1.5" />
      <circle cx="32" cy="32" r="20" stroke="#71717a" stroke-width="1.5" stroke-dasharray="8 4" class="spin-counter" />
      <circle cx="32" cy="32" r="12" stroke="#ffffff" stroke-width="2" stroke-dasharray="16 8" class="spin" />
      <circle cx="32" cy="32" r="4" fill="#ffffff" />
    </svg>
  </div>
  <h1>Zara</h1>
  <p>AI Mission Control</p>
  __ERROR__
  <form method="POST" action="/login">
    <input type="password" name="password" placeholder="Enter security key"
           autofocus autocomplete="current-password">
    <button type="submit">Unlock System</button>
  </form>
</div>
</body>
</html>"""

# ── HTML: Dashboard ───────────────────────────────────────────────────────────

_DASHBOARD_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#000000">
<title>Zara Mission Control</title>
<link rel="manifest" href="/manifest.json">
<link href="/fonts.css" rel="stylesheet">
<style>
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}
:root {
  --bg: #000000;
  --card: #09090b;
  --card-g: #18181b;
  --border: #27272a;
  --border-focus: #ffffff;
  --text: #ffffff;
  --text-muted: #a1a1aa;
  --text-dim: #71717a;
  --accent: #ffffff;
  --accent-dim: #27272a;
  --terminal: #09090b;
  --terminal-text: #f4f4f5;
  --font-sans: 'Outfit', system-ui, sans-serif;
  --font-mono: 'Fira Code', monospace;
}
body {
  background-color: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}
header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: calc(14px + env(safe-area-inset-top)) 20px 14px;
  background: rgba(0, 0, 0, 0.85);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 999;
}
header h1 {
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 8px;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 12px;
}
#clock {
  font-size: 0.8rem;
  font-weight: 500;
  color: var(--text);
  background: var(--card-g);
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
}
.logout-btn {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-muted);
  font-size: .8rem;
  cursor: pointer;
  padding: 4px 10px;
  border-radius: 6px;
  transition: all 0.2s;
  font-family: inherit;
}
.logout-btn:hover {
  color: var(--text);
  border-color: var(--border-focus);
}

/* Bottom Navigation Bar */
.bottom-nav {
  position: fixed;
  bottom: 0;
  left: 50%;
  transform: translateX(-50%);
  width: 100%;
  max-width: 600px;
  height: calc(64px + env(safe-area-inset-bottom));
  background: rgba(9, 9, 11, 0.95);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border-top: 1px solid var(--border);
  border-left: 1px solid var(--border);
  border-right: 1px solid var(--border);
  border-top-left-radius: 16px;
  border-top-right-radius: 16px;
  display: flex;
  justify-content: space-around;
  align-items: stretch;
  z-index: 1000;
  padding-bottom: env(safe-area-inset-bottom);
  box-shadow: 0 -8px 24px rgba(0, 0, 0, 0.6);
}
.bottom-nav-btn {
  flex: 1;
  height: 64px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: transparent;
  border: none;
  color: var(--text-muted);
  cursor: pointer;
  transition: all 0.2s ease;
  font-family: var(--font-sans);
  text-decoration: none;
  gap: 3px;
  -webkit-tap-highlight-color: transparent;
}
.bottom-nav-btn svg {
  width: 20px;
  height: 20px;
  stroke: var(--text-muted);
  fill: none;
  stroke-width: 2;
  transition: stroke 0.2s ease, transform 0.2s ease;
}
.bottom-nav-btn span {
  font-size: 0.72rem;
  font-weight: 500;
  transition: color 0.2s ease;
}
.bottom-nav-btn.active {
  color: var(--text);
}
.bottom-nav-btn.active svg {
  stroke: var(--text);
  transform: translateY(-1px);
}
.bottom-nav-btn.active span {
  color: var(--text);
  font-weight: 600;
}

/* Content Container */
main {
  flex: 1;
  padding: 20px 16px;
  max-width: 1000px;
  width: 100%;
  margin: 0 auto;
  padding-bottom: 96px; /* Space for sticky bottom navigation */
}
.tab-content {
  display: none;
  animation: fadeIn 0.3s ease;
}
.tab-content.active {
  display: block;
}
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Grid & Cards */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 16px;
}
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
  transition: border-color 0.2s;
}
.card:hover {
  border-color: var(--border-focus);
}
.card h2 {
  font-size: .8rem;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--text-muted);
  margin-bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
}

/* Weather UI */
.w-main {
  display: flex;
  align-items: center;
  gap: 16px;
}
.w-icon {
  font-size: 2.2rem;
  filter: grayscale(100%);
}
.w-temp {
  font-size: 2.2rem;
  font-weight: 700;
  color: var(--text);
}
.w-desc {
  color: var(--text-muted);
  font-size: 0.85rem;
}

/* Mode Control */
.mode-btns {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}
.mbtn {
  padding: 8px 16px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: transparent;
  color: var(--text-muted);
  font-size: .85rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  min-height: 40px;
}
.mbtn.active {
  background: #ffffff;
  border-color: #ffffff;
  color: #000000;
  font-weight: 600;
}
.mbtn:hover:not(.active) {
  border-color: var(--border-focus);
  color: var(--text);
}
.slider-row {
  display: flex;
  align-items: center;
  gap: 12px;
  background: var(--card-g);
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
}
.slider-row label {
  font-size: .8rem;
  color: var(--text-muted);
  min-width: 70px;
}
input[type=range] {
  flex: 1;
  accent-color: #ffffff;
  cursor: pointer;
  height: 36px;
}
.sl-val {
  font-size: .9rem;
  font-weight: 600;
  color: var(--text);
  min-width: 20px;
  text-align: right;
}

/* Stats */
.stat {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 0;
  border-bottom: 1px solid var(--border);
}
.stat:last-child {
  border: none;
}
.stat-info {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.stat-label {
  font-size: .85rem;
  color: var(--text-muted);
}
.stat-val {
  font-size: .85rem;
  font-weight: 600;
  color: var(--text);
}
.bar {
  height: 6px;
  background: #27272a;
  border-radius: 3px;
  width: 100px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 3px;
  background: #ffffff;
  transition: width .6s cubic-bezier(0.4,0,0.2,1);
}

/* Forms & Inputs */
.form-group {
  margin-bottom: 12px;
}
.form-group label {
  display: block;
  font-size: 0.75rem;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-bottom: 4px;
  letter-spacing: 0.05em;
}
.input-field, select, textarea {
  width: 100%;
  background: #000000;
  border: 1px solid var(--border);
  border-radius: 8px;
  color: var(--text);
  font-size: 1rem;
  padding: 10px 12px;
  outline: none;
  font-family: inherit;
  transition: all 0.2s;
  min-height: 44px;
}
.input-field:focus, select:focus, textarea:focus {
  border-color: var(--border-focus);
}
textarea {
  min-height: 100px;
  resize: vertical;
}
.btn-primary {
  width: 100%;
  height: 44px;
  background: #ffffff;
  border: none;
  border-radius: 8px;
  color: #000000;
  font-size: .9rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  -webkit-tap-highlight-color: transparent;
}
.btn-primary:hover {
  background: #e4e4e7;
}
.btn-primary:active {
  background: #d4d4d8;
}
.btn-secondary {
  height: 38px;
  padding: 0 16px;
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 6px;
  color: var(--text-muted);
  font-size: .85rem;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.btn-secondary:hover {
  border-color: var(--border-focus);
  color: var(--text);
}

/* Sub-Agents UI */
.agent-card {
  background: var(--card-g);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  transition: all 0.2s;
}
.agent-card:hover {
  border-color: var(--border-focus);
}
.agent-info h3 {
  font-size: .95rem;
  color: var(--text);
  margin-bottom: 4px;
}
.agent-info p {
  font-size: 0.8rem;
  color: var(--text-muted);
}
.terminal-box {
  background: var(--terminal);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  font-family: var(--font-mono);
  font-size: 0.82rem;
  color: var(--terminal-text);
  overflow-y: auto;
  min-height: 200px;
  max-height: 360px;
  white-space: pre-wrap;
  position: relative;
}

/* Loader */
.spinner {
  width: 16px;
  height: 16px;
  border: 2px solid rgba(0, 0, 0, 0.2);
  border-top-color: #000000;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
  display: none;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Tools Search Panel */
.tools-search {
  margin-bottom: 12px;
}
.tool-item {
  background: var(--card-g);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 8px;
  transition: all 0.2s;
}
.tool-item:hover {
  border-color: var(--border-focus);
}
.tool-name {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--text);
  margin-bottom: 4px;
  font-family: var(--font-mono);
}
.tool-desc {
  font-size: 0.8rem;
  color: var(--text-muted);
  margin-bottom: 6px;
}
.tool-params {
  font-size: 0.72rem;
  font-family: var(--font-mono);
  color: var(--text-muted);
  background: var(--border);
  padding: 4px 8px;
  border-radius: 4px;
  display: inline-block;
}

/* Terminal Logger */
.log-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.log-terminal {
  min-height: 360px;
  max-height: 480px;
  color: #e4e4e7;
}

/* Toast styling */
.toast {
  position: fixed;
  bottom: 96px;
  left: 50%;
  transform: translateX(-50%);
  background: #ffffff;
  color: #000000;
  padding: 10px 20px;
  border-radius: 20px;
  font-size: .85rem;
  font-weight: 600;
  opacity: 0;
  transition: all 0.3s;
  pointer-events: none;
  z-index: 9999;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
}
.toast.show {
  opacity: 1;
  bottom: 106px;
}
.sub-note {
  font-size: .78rem;
  color: var(--text-dim);
  margin-top: 8px;
  display: flex;
  align-items: center;
  gap: 4px;
}
.sub-note.ok {
  color: var(--text-muted);
}

@media (max-width: 768px) {
  header {
    padding: calc(44px + env(safe-area-inset-top)) 16px 12px;
  }
  main {
    padding: 14px 12px 120px;
  }
  .grid {
    grid-template-columns: 1fr;
    gap: 12px;
  }
  .card {
    padding: 16px;
}
/* Notification Item Styles */
.notifications-container {
  max-height: calc(100vh - 200px);
  overflow-y: auto;
  padding-right: 4px;
}
.notif-item {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 14px 18px;
  background: rgba(255,255,255,0.02);
  border: 1px solid var(--border);
  border-radius: 8px;
  transition: transform 0.2s, background-color 0.2s;
}
.notif-item:hover {
  background: rgba(255,255,255,0.05);
  transform: translateY(-1px);
}
.notif-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.notif-title {
  font-weight: 600;
  color: var(--accent);
  font-size: 1rem;
}
.notif-time {
  font-size: 0.8rem;
  color: var(--text-dim);
}
.notif-body {
  font-size: 0.92rem;
  color: var(--text);
  line-height: 1.4;
  white-space: pre-wrap;
}
.notif-url {
  font-size: 0.8rem;
  color: var(--accent);
  text-decoration: none;
  word-break: break-all;
  display: inline-block;
  margin-top: 4px;
}
.notif-url:hover {
  text-decoration: underline;
}
</style>
</head>
<body>

<header>
  <h1>ZARA</h1>
  <div class="header-right">
    <span id="clock">--:--</span>
    <form method="POST" action="/logout" style="display:inline">
      <button class="logout-btn" type="submit">Sign out</button>
    </form>
  </div>
</header>

<nav class="bottom-nav">
  <button class="bottom-nav-btn active" data-tab="dashboard" onclick="switchTab('dashboard')">
    <svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><polyline points="9 22 9 12 15 12 15 22"></polyline></svg>
    <span>Home</span>
  </button>
  <button class="bottom-nav-btn" data-tab="chat" onclick="switchTab('chat')">
    <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
    <span>Chat</span>
  </button>
  <button class="bottom-nav-btn" data-tab="notifications" onclick="switchTab('notifications')">
    <svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path><path d="M13.73 21a2 2 0 0 1-3.46 0"></path></svg>
    <span>Notifs</span>
  </button>
  <button class="bottom-nav-btn" data-tab="subagents" onclick="switchTab('subagents')">
    <svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect><line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line><line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line><line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="15" x2="23" y2="15"></line><line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="15" x2="4" y2="15"></line></svg>
    <span>Agents</span>
  </button>
  <button class="bottom-nav-btn" data-tab="tools" onclick="switchTab('tools')">
    <svg viewBox="0 0 24 24"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"></path></svg>
    <span>Tools</span>
  </button>
  <button class="bottom-nav-btn" data-tab="sandbox" onclick="switchTab('sandbox')">
    <svg viewBox="0 0 24 24"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg>
    <span>Sandbox</span>
  </button>
  <button class="bottom-nav-btn" data-tab="logs" onclick="switchTab('logs')">
    <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>
    <span>Logs</span>
  </button>
</nav>

<main>
  <!-- TAB: Dashboard -->
  <section class="tab-content active" id="tab-dashboard">
    <div class="grid">
      <!-- Weather -->
      <div class="card">
        <h2>🌤 Weather Forecast</h2>
        <div class="w-main">
          <div class="w-icon" id="w-icon">⏳</div>
          <div>
            <div class="w-temp" id="w-temp">--°</div>
            <div class="w-desc" id="w-desc">Loading...</div>
          </div>
        </div>
      </div>

      <!-- Mode Control -->
      <div class="card">
        <h2>🎭 Zara Mode Selector</h2>
        <div class="mode-btns">
          <button class="mbtn" data-mode="casual" onclick="setMode(this)">Casual</button>
          <button class="mbtn" data-mode="friday" onclick="setMode(this)">Friday</button>
          <button class="mbtn" data-mode="jarvis" onclick="setMode(this)">Jarvis</button>
          <button class="mbtn" data-mode="pro" onclick="setMode(this)">Pro</button>
          <button class="mbtn" data-mode="hermes" onclick="setMode(this)">Hermes</button>
        </div>
      </div>

      <!-- System Stats -->
      <div class="card">
        <h2>📊 System Stats</h2>
        <div id="stats">
          <div class="stat"><span class="stat-label">Loading...</span></div>
        </div>
      </div>

      <!-- Push Notifications -->
      <div class="card">
        <h2>🔔 Web Push Alerts</h2>
        <div class="pf">
          <div class="form-group">
            <label>Alert Title</label>
            <input type="text" class="input-field" id="p-title" placeholder="Title" value="Message from Dashboard">
          </div>
          <div class="form-group">
            <label>Message Content</label>
            <input type="text" class="input-field" id="p-body" placeholder="Message" value="Mission control active. 🚀">
          </div>
          <button class="btn-primary" onclick="sendPush()">Send Alert</button>
        </div>
        <div style="margin-top:14px;display:flex;justify-content:space-between;align-items:center">
          <button class="btn-secondary" onclick="subscribePush()">Subscribe Device</button>
          <div class="sub-note" id="sub-note">Checking status...</div>
        </div>
      </div>

      <!-- iPhone Widget Card -->
      <div class="card">
        <h2>📱 iOS Home Widget</h2>
        <p style="font-size:0.85rem;color:var(--text-muted);margin-bottom:16px;line-height:1.4">
          Monitor your assistant's active mode, connection state, and device health directly from your iPhone Home Screen using <strong>Scriptable</strong>.
        </p>
        <button class="btn-primary" onclick="copyWidgetCode()" style="width:100%">📋 Copy Scriptable Code</button>
        <div style="margin-top:14px;font-size:0.75rem;color:var(--text-dim);line-height:1.4">
          <span style="display:block;margin-bottom:4px;font-weight:600;color:var(--text-muted)">To setup:</span>
          1. Install <strong>Scriptable</strong> from App Store.<br>
          2. Create a new script, paste the copied code, and name it "Zara".<br>
          3. Add a Scriptable widget to your Home Screen and select "Zara".
        </div>
      </div>
    </div>
  </section>

  <!-- TAB: Sub-Agents -->
  <section class="tab-content" id="tab-subagents">
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px">
      <div class="card">
        <h2>⚡ Working Right Now</h2>
        <div id="agents-active">
          <div class="stat"><span class="stat-label">Loading…</span></div>
        </div>
      </div>
      <div class="card">
        <h2>🤖 Registered Sub-Agents</h2>
        <div id="subagents-list">
          <div class="stat"><span class="stat-label">Loading sub-agents...</span></div>
        </div>
      </div>
      
      <div class="card">
        <h2>🎯 Quick Task Runner</h2>
        <div class="form-group">
          <label>Target Sub-Agent</label>
          <select id="run-agent-select">
            <!-- Dynamically populated -->
          </select>
        </div>
        <div class="form-group">
          <label>Task Instruction</label>
          <textarea id="run-agent-task" rows="4" placeholder="Enter task, e.g. search for AI developer jobs in remote location or unread gmail..."></textarea>
        </div>
        <button class="btn-primary" onclick="runSubAgent()">
          <div class="spinner" id="agent-spinner"></div>
          <span>Deploy Sub-Agent Task</span>
        </button>
      </div>
    </div>
    
    <div class="card" style="margin-top:16px">
      <h2>📟 Sub-Agent Output Terminal</h2>
      <div class="terminal-box" id="agent-terminal">Waiting to deploy task...</div>
    </div>
  </section>

  <!-- TAB: Tools Registry -->
  <section class="tab-content" id="tab-tools">
    <div class="card">
      <div class="tools-search">
        <input type="text" class="input-field" id="tools-search-input" placeholder="Search tool registry by name or description..." oninput="filterTools(this.value)">
      </div>
      <h2>🔧 Active Tools Registry</h2>
      <div id="tools-list" style="max-height:600px;overflow-y:auto;padding-right:4px">
        <div class="stat"><span class="stat-label">Loading tools...</span></div>
      </div>
    </div>
  </section>

  <!-- TAB: Chat -->
  <section class="tab-content" id="tab-chat">
    <div class="card" style="display:flex;flex-direction:column;height:calc(100vh - 210px);min-height:420px">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px">
        <h2 style="margin:0">💬 Chat</h2>
        <select id="chat-agent" class="input-field" style="width:auto;padding:6px 10px;font-size:0.82rem">
          <option value="">Zara</option>
          <option value="rhea">Rhea · coder</option>
          <option value="sia">Sia · reasoner</option>
          <option value="zoya">Zoya · researcher</option>
          <option value="nova">Nova · ml</option>
          <option value="myra">Myra · recruiter</option>
        </select>
      </div>
      <p style="font-size:0.72rem;color:var(--text-muted);margin:0 0 10px">Pick who to talk to above, or type <b>@rhea</b> / <b>@sia</b> / <b>@zoya</b> / <b>@nova</b> / <b>@myra</b> to call an agent directly. Files come back as download links.</p>
      <div id="chat-messages" style="flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding:4px 2px"></div>
      <div style="display:flex;gap:8px;margin-top:10px">
        <input type="text" class="input-field" id="chat-input" placeholder="Message Zara…" style="flex:1" onkeydown="if(event.key==='Enter'){event.preventDefault();sendChat();}">
        <button class="btn-primary" onclick="sendChat()" style="width:auto;padding:0 18px"><span>Send</span></button>
      </div>
    </div>
  </section>

  <!-- TAB: Code Sandbox -->
  <section class="tab-content" id="tab-sandbox">
    <div class="card">
      <h2>🐍 Sandbox Playground</h2>
      <p style="font-size:0.8rem;color:var(--text-muted);margin-bottom:14px">Execute arbitrary Python scripts directly inside the Termux environment subprocess sandbox.</p>
      <div class="form-group">
        <textarea id="sandbox-code" rows="12" style="font-family:var(--font-mono);font-size:0.9rem;color:#bae6fd" placeholder="import os&#10;print('Hello from Zara Sandbox!')&#10;print('Directory:', os.getcwd())"></textarea>
      </div>
      <button class="btn-primary" onclick="runSandboxCode()">
        <div class="spinner" id="sandbox-spinner"></div>
        <span>Execute Script</span>
      </button>
      
      <div style="margin-top:16px">
        <h2 style="font-size:0.75rem;text-transform:uppercase;color:var(--text-muted);margin-bottom:8px">Sandbox Terminal Output</h2>
        <div class="terminal-box" id="sandbox-terminal" style="color:#ffffff">Script output will appear here...</div>
      </div>
    </div>
  </section>

  <!-- TAB: Diagnostics Terminal -->
  <section class="tab-content" id="tab-logs">
    <div class="card">
      <div class="log-header">
        <h2>📄 Live Agent Diagnostics</h2>
        <div style="display:flex;gap:12px;align-items:center">
          <label style="font-size:0.8rem;color:var(--text-muted);display:flex;align-items:center;gap:6px">
            <input type="checkbox" id="auto-refresh-logs" checked> Auto-refresh (15s)
          </label>
          <button class="btn-secondary" onclick="loadLogs()">Refresh</button>
        </div>
      </div>
      <div class="terminal-box log-terminal" id="logs-terminal">Loading diagnostics log stream...</div>
    </div>
  </section>

  <!-- TAB: Notifications History -->
  <section class="tab-content" id="tab-notifications">
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 20px">
        <h2>🔔 Notifications History</h2>
        <button class="btn-secondary" style="background:#ff4444; border-color:#ff4444; color:white" onclick="clearNotifications()">Clear History</button>
      </div>
      <div class="notifications-container" id="notifications-list">
        <div style="color:var(--text-dim); text-align:center; padding:40px">No notifications recorded yet.</div>
      </div>
    </div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
/* ZARA_DYNAMIC_VARS */

// ── Safe Fetch Wrapper ──────────────────────────────────────────────────────
async function safeFetch(url, options) {
  const resp = await fetch(url, options);
  if (resp.status === 401 || resp.status === 403) {
    window.location.href = '/login';
    throw new Error('Unauthorized');
  }
  return resp;
}

// ── Clock ──────────────────────────────────────────────────────────────────
function tick() {
  document.getElementById('clock').textContent =
    new Date().toLocaleTimeString('en-IN',{hour:'2-digit',minute:'2-digit'});
}
tick(); setInterval(tick, 1000);

// ── Toast ──────────────────────────────────────────────────────────────────
function toast(msg, ms=2600) {
  const el=document.getElementById('toast');
  el.textContent=msg; el.classList.add('show');
  setTimeout(()=>el.classList.remove('show'),ms);
}

// ── Tab Switching ──────────────────────────────────────────────────────────
function switchTab(tabId) {
  document.querySelectorAll('.bottom-nav-btn').forEach(btn=>{
    btn.classList.toggle('active', btn.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-content').forEach(content=>{
    content.classList.toggle('active', content.id === `tab-${tabId}`);
  });
  
  // Custom actions per tab load
  if(tabId === 'chat') loadChat();
  if(tabId === 'subagents') loadSubAgents();
  if(tabId === 'tools') loadTools();
  if(tabId === 'logs') loadLogs();
  if(tabId === 'notifications') loadNotificationsHistory();
}

// ── Weather ────────────────────────────────────────────────────────────────
async function loadWeather() {
  try {
    const d=await(await safeFetch('/api/weather')).json();
    document.getElementById('w-icon').textContent = d.icon||'🌡️';
    document.getElementById('w-temp').textContent = d.temp!==undefined?d.temp+'°C':'--°';
    document.getElementById('w-desc').textContent = d.desc||'--';
  } catch { document.getElementById('w-desc').textContent='Unavailable'; }
}
loadWeather(); setInterval(loadWeather, 900000);

// ── Chat ─────────────────────────────────────────────────────────────────────
function chatEsc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function chatLinkify(s){
  return chatEsc(s).replace(/(https?:\\/\\/[^\\s]+)/g,
    '<a href="$1" target="_blank" rel="noopener" style="color:#7dd3fc;word-break:break-all">$1</a>');
}
function chatBubble(role, content){
  const wrap=document.createElement('div');
  const me = role==='user';
  wrap.style.cssText='max-width:85%;padding:9px 12px;border-radius:14px;font-size:0.9rem;'+
    'white-space:pre-wrap;word-break:break-word;line-height:1.4;'+
    (me?'align-self:flex-end;background:#2563eb;color:#fff;border-bottom-right-radius:4px'
       :'align-self:flex-start;background:#1c1c1e;color:#e5e5e7;border-bottom-left-radius:4px');
  wrap.innerHTML=chatLinkify(content);
  return wrap;
}
let chatBusy=false;
async function loadChat(){
  const box=document.getElementById('chat-messages');
  if(box.dataset.loaded) return;
  box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">Loading…</div>';
  try{
    const h=await(await safeFetch('/api/chat/history')).json();
    box.innerHTML='';
    (h||[]).forEach(m=>box.appendChild(chatBubble(m.role==='user'?'user':'assistant', m.content||'')));
    if(!box.children.length) box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">No messages yet — say hi 👋</div>';
    box.dataset.loaded='1';
    box.scrollTop=box.scrollHeight;
  }catch{ box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">Could not load history</div>'; }
}
async function sendChat(){
  if(chatBusy) return;
  const inp=document.getElementById('chat-input');
  const box=document.getElementById('chat-messages');
  const agent=document.getElementById('chat-agent').value;
  const msg=inp.value.trim();
  if(!msg) return;
  if(box.querySelector('div[style*="text-align:center"]')) box.innerHTML='';
  chatBusy=true; inp.value='';
  box.appendChild(chatBubble('user',msg));
  const thinking=chatBubble('assistant','…');
  box.appendChild(thinking); box.scrollTop=box.scrollHeight;
  try{
    const r=await safeFetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:msg, agent:agent})});
    const d=await r.json();
    thinking.innerHTML=chatLinkify(d.reply || d.error || '(no reply)');
  }catch(e){
    thinking.innerHTML=chatLinkify('❌ '+e.message);
  }
  chatBusy=false; box.scrollTop=box.scrollHeight;
}

// ── Mode ───────────────────────────────────────────────────────────────────
function applyMode(mode) {
  document.querySelectorAll('.mbtn').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));
}
applyMode(ZARA_MODE);

async function setMode(btn) {
  ZARA_MODE=btn.dataset.mode;
  applyMode(ZARA_MODE);
  try{
    await safeFetch('/api/mode',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({mode:ZARA_MODE})});
    toast('Mode: '+ZARA_MODE);
  } catch{ toast('Save failed'); }
}

// ── Stats ──────────────────────────────────────────────────────────────────
async function loadStats() {
  try {
    const d=await(await safeFetch('/api/stats')).json();
    let html='';
    
    // CPU Progress Bar (Vibrant Orange/Red)
    if(d.cpu_pct !== undefined){
      html+=`<div class="stat"><div><div class="stat-label">CPU Load</div>
        <div class="bar"><div class="bar-fill" style="width:${d.cpu_pct}%; background: linear-gradient(90deg, #ff4500, #ff8c00)"></div></div></div>
        <span class="stat-val">${d.cpu || '0%'}</span></div>`;
    }
    
    // Memory Progress Bar (Vibrant Purple/Magenta)
    if(d.memory){
      const p=d.memory_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Memory</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #9400d3, #ff00ff)"></div></div></div>
        <span class="stat-val">${d.memory}</span></div>`;
    }
    
    // Storage Progress Bar (Vibrant Blue)
    if(d.storage){
      const p=d.storage_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Disk Storage</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #00bfff, #1e90ff)"></div></div></div>
        <span class="stat-val">${d.storage}</span></div>`;
    }

    // Battery Progress Bar (Vibrant Green/Teal)
    if(d.battery){
      const p=d.battery_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Phone Battery</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #00ff7f, #00f5ff)"></div></div></div>
        <span class="stat-val">${d.battery}</span></div>`;
    }
    
    // Ollama Health Status Badge
    if(d.ollama){
      const badgeColor = d.ollama_ok ? '#00ff7f' : '#ff4500';
      const shadow = d.ollama_ok ? '0 0 8px rgba(0, 255, 127, 0.4)' : '0 0 8px rgba(255, 69, 0, 0.4)';
      html+=`<div class="stat-info" style="margin-top:8px"><span class="stat-label">Ollama LLM</span>
        <span class="stat-val" style="color:${badgeColor}; text-shadow:${shadow}">● ${d.ollama}</span></div>`;
    }
    
    if(d.uptime)  html+=`<div class="stat-info" style="margin-top:8px"><span class="stat-label">System Uptime</span><span class="stat-val">${d.uptime}</span></div>`;
    document.getElementById('stats').innerHTML=html||'<div class="stat"><span class="stat-label">N/A</span></div>';
  } catch{}
}
loadStats(); setInterval(loadStats, 15000);

// ── Live agent status ──────────────────────────────────────────────────────
// Reads /api/agents/active, which is backed by core/agent_status — a FILE,
// because the bot runs sub-agents in a different process and this server's
// own Gateway never sees them.
let _agentKeys = '';
function _agAgo(s){ if(s==null) return ''; s=Math.max(0,Math.round(s));
  return s<60 ? s+'s' : (s<3600 ? Math.round(s/60)+'m' : (s/3600).toFixed(1)+'h'); }
function _agEsc(t){ const d=document.createElement('div'); d.textContent=(t==null?'':String(t)); return d.innerHTML; }

async function loadAgentStatus(){
  try{
    const snap = await (await safeFetch('/api/agents/active')).json();
    const box = document.getElementById('agents-active');
    const act = snap.active || [];
    if(box){
      if(!act.length){
        const r=(snap.recent||[])[0];
        box.innerHTML = '<div class="stat"><span class="stat-label">Nobody working'
          + (r ? ' · last: '+_agEsc(r.pet||r.agent)+' '+_agEsc(r.status) : '')
          + '</span></div>';
      } else {
        box.innerHTML = act.map(a =>
          '<div class="stat"><span class="stat-label">⚡ '+_agEsc(a.pet||a.agent)
          + ' — '+_agEsc(a.task||'')+'</span><span class="stat-value">'
          + _agAgo(a.running_for_s)+'</span></div>').join('');
      }
    }
    // badge the registered cards
    document.querySelectorAll('.agent-card h3').forEach(h=>{
      const nm=(h.textContent||'').replace(/[^A-Za-z_]/g,'').toLowerCase();
      const on=act.some(a=>(a.agent||'').toLowerCase()===nm||(a.pet||'').toLowerCase()===nm);
      h.style.opacity = on ? '1' : '';
      if(on && !/⚡/.test(h.textContent)) h.textContent = '⚡ '+h.textContent;
      if(!on) h.textContent = h.textContent.replace(/^⚡ /,'');
    });
    // notify on completion, only in a tab that saw it start
    const keys = act.map(a=>a.agent+':'+(a.chat_id??'')).sort().join(',');
    if(_agentKeys && keys !== _agentKeys){
      _agentKeys.split(',').filter(k=>k && !keys.split(',').includes(k)).forEach(k=>{
        const rec=(snap.recent||[]).find(r=>(r.agent+':'+(r.chat_id??''))===k);
        if(rec && 'Notification' in window && Notification.permission==='granted'){
          new Notification((rec.pet||rec.agent)+' '+(rec.status==='success'?'finished':'hit a problem'),
            {body:(rec.summary||'').slice(0,140), tag:k});
        }
        if(rec && typeof toast==='function') toast((rec.pet||rec.agent)+' '+rec.status);
      });
    }
    _agentKeys = keys;
  }catch(e){ /* offline or logged out — retry next tick */ }
}
loadAgentStatus(); setInterval(loadAgentStatus, 5000);

// ── Sub-Agents Logic ───────────────────────────────────────────────────────
let loadedSubAgents = [];
async function loadSubAgents() {
  try {
    const list = await (await safeFetch('/api/subagents')).json();
    if (!Array.isArray(list)) {
      document.getElementById('subagents-list').innerHTML = `<p style="color:#ffffff">Failed to load sub-agents: ${(list && list.error) || 'Invalid format'}</p>`;
      return;
    }
    loadedSubAgents = list;
    
    let html = '';
    let selectHtml = '';
    list.forEach(agent => {
      html += `
        <div class="agent-card">
          <div class="agent-info">
            <h3>🤖 ${agent.name}</h3>
            <p>${agent.description}</p>
          </div>
        </div>
      `;
      selectHtml += `<option value="${agent.name}">${agent.name.toUpperCase()}</option>`;
    });
    
    document.getElementById('subagents-list').innerHTML = html || '<p>No sub-agents found.</p>';
    document.getElementById('run-agent-select').innerHTML = selectHtml;
  } catch(e) {
    document.getElementById('subagents-list').innerHTML = '<p style="color:#ffffff">Failed to load sub-agents.</p>';
  }
}

async function runSubAgent() {
  const agent = document.getElementById('run-agent-select').value;
  const task = document.getElementById('run-agent-task').value.trim();
  if(!task) { toast('Please specify task instructions'); return; }
  
  const spinner = document.getElementById('agent-spinner');
  const terminal = document.getElementById('agent-terminal');
  
  spinner.style.display = 'block';
  terminal.textContent = `🚀 Deploying sub-agent task...\nTarget: ${agent}\nTask: "${task}"\nProcessing...`;
  
  try {
    const r = await safeFetch('/api/run_subagent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ agent, task })
    });
    const d = await r.json();
    spinner.style.display = 'none';
    
    if(d.status === 'ok') {
      terminal.textContent = `✅ Execution Successful!\n\n${d.output}`;
      toast('Task complete! ✅');
    } else {
      terminal.textContent = `❌ Execution Error:\n\n${d.output || 'Unknown sub-agent error.'}`;
      toast('Task failed ❌');
    }
  } catch(e) {
    spinner.style.display = 'none';
    terminal.textContent = `❌ Network/Connection Crash:\n\n${e.message}`;
    toast('Task error');
  }
}

// ── Tools Registry Logic ────────────────────────────────────────────────────
let loadedTools = [];
async function loadTools() {
  try {
    const list = await (await safeFetch('/api/tools')).json();
    if (!Array.isArray(list)) {
      document.getElementById('tools-list').innerHTML = `<p style="color:#ffffff">Failed to load tools: ${(list && list.error) || 'Invalid format'}</p>`;
      return;
    }
    loadedTools = list;
    renderTools(list);
  } catch(e) {
    document.getElementById('tools-list').innerHTML = '<p style="color:#ffffff">Failed to load tools.</p>';
  }
}

function renderTools(tools) {
  let html = '';
  tools.forEach(tool => {
    const paramsList = Object.keys(tool.parameters).join(', ') || 'none';
    html += `
      <div class="tool-item">
        <div class="tool-name">⚡ ${tool.name}</div>
        <div class="tool-desc">${tool.description}</div>
        <div class="tool-params">Parameters: [ ${paramsList} ]</div>
      </div>
    `;
  });
  document.getElementById('tools-list').innerHTML = html || '<p>No matching tools found.</p>';
}

function filterTools(query) {
  const q = query.toLowerCase().trim();
  if(!q) { renderTools(loadedTools); return; }
  const filtered = loadedTools.filter(t => 
    t.name.toLowerCase().includes(q) || 
    t.description.toLowerCase().includes(q)
  );
  renderTools(filtered);
}

// ── Sandbox Playground Logic ────────────────────────────────────────────────
async function runSandboxCode() {
  const code = document.getElementById('sandbox-code').value.trim();
  if(!code) { toast('Please write some Python code'); return; }
  
  const spinner = document.getElementById('sandbox-spinner');
  const terminal = document.getElementById('sandbox-terminal');
  
  spinner.style.display = 'block';
  terminal.textContent = '🐍 Sandboxing Python script in Termux subprocess...';
  
  try {
    const r = await safeFetch('/api/run_sandbox', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ code })
    });
    const d = await r.json();
    spinner.style.display = 'none';
    
    let text = `🐍 Exit code: ${d.exit_code}\n\n`;
    if(d.stdout) text += `[stdout]\n${d.stdout}\n`;
    if(d.stderr) text += `[stderr]\n${d.stderr}\n`;
    if(!d.stdout && !d.stderr) text += `(Script completed with no standard outputs)`;
    
    terminal.textContent = text;
    terminal.style.color = '#ffffff';
    toast('Code executed');
  } catch(e) {
    spinner.style.display = 'none';
    terminal.textContent = `❌ Network Error: ${e.message}`;
    terminal.style.color = '#ffffff';
    toast('Sandbox error');
  }
}

// ── Notifications History Logic ──────────────────────────────────────────────
async function loadNotificationsHistory() {
  const container = document.getElementById('notifications-list');
  container.innerHTML = '<div style="color:var(--text-dim); text-align:center; padding:40px">Loading notifications...</div>';
  try {
    const list = await (await safeFetch('/api/notifications/history')).json();
    if (!Array.isArray(list)) {
      container.innerHTML = '<div style="color:#ffffff; text-align:center; padding:40px">❌ Failed to load notifications.</div>';
      return;
    }
    let html = '';
    if (list.length === 0) {
      html = '<div style="color:var(--text-dim); text-align:center; padding:40px">No notifications recorded yet.</div>';
    } else {
      list.forEach(notif => {
        const urlHtml = notif.url && notif.url !== '/' ? `
          <a href="${notif.url}" target="_blank" class="notif-url">🔗 Open Link: ${notif.url}</a>
        ` : '';
        html += `
          <div class="notif-item">
            <div class="notif-header">
              <span class="notif-title">🔔 ${notif.title || 'Zara'}</span>
              <span class="notif-time">${notif.ts || ''}</span>
            </div>
            <div class="notif-body">${notif.body || ''}</div>
            ${urlHtml}
          </div>
        `;
      });
    }
    container.innerHTML = html;
  } catch(e) {
    container.innerHTML = `<div style="color:#ffffff; text-align:center; padding:40px">❌ Failed to load notifications: ${e.message}</div>`;
  }
}

async function clearNotifications() {
  if (!confirm('Are you sure you want to clear notifications history?')) return;
  try {
    await safeFetch('/api/notifications/clear', { method: 'POST' });
    toast('Notifications history cleared 🔔');
    loadNotificationsHistory();
  } catch(e) {
    toast('❌ Failed to clear notifications');
  }
}

// ── Diagnostics Logger Logic ────────────────────────────────────────────────
async function loadLogs() {
  const terminal = document.getElementById('logs-terminal');
  try {
    const d = await (await safeFetch('/api/logs')).json();
    if(d.logs) {
      terminal.textContent = d.logs;
      terminal.scrollTop = terminal.scrollHeight;
    } else {
      terminal.textContent = 'Diagnostic logs are currently empty.';
    }
  } catch(e) {
    terminal.textContent = `❌ Unable to retrieve logs: ${e.message}`;
  }
}

// Logs auto refresh
setInterval(() => {
  const check = document.getElementById('auto-refresh-logs');
  const activeTab = document.querySelector('.bottom-nav-btn.active').dataset.tab;
  if(check && check.checked && activeTab === 'logs') {
    loadLogs();
  }
}, 15000);

// ── Push ───────────────────────────────────────────────────────────────────
function b64ToUint8(b64) {
  const pad='='.repeat((4-b64.length%4)%4);
  const b=atob((b64+pad).replace(/-/g,'+').replace(/_/g,'/'));
  const out=new Uint8Array(b.length);
  for(let i=0;i<b.length;++i) out[i]=b.charCodeAt(i);
  return out;
}

async function subscribePush() {
  if(!VAPID_PUBLIC){
    toast('Push unavailable — VAPID not configured'); return;
  }
  if(!('serviceWorker' in navigator)||!('PushManager' in window)){
    toast('Push not supported here'); return;
  }
  try {
    const perm=await Notification.requestPermission();
    if(perm!=='granted'){ toast('Permission denied'); return; }
    const reg=await navigator.serviceWorker.ready;
    const existing=await reg.pushManager.getSubscription();
    if(existing) await existing.unsubscribe();
    const sub=await reg.pushManager.subscribe({
      userVisibleOnly:true,
      applicationServerKey:b64ToUint8(VAPID_PUBLIC),
    });
    const r=await safeFetch('/api/push/subscribe',{
      method:'POST',headers:{'Content-Type':'application/json'},
      credentials:'include',
      body:JSON.stringify(sub.toJSON()),
    });
    const d=await r.json();
    if(d.status==='ok'){
      const note=document.getElementById('sub-note');
      note.textContent='✅ Subscribed';
      note.className='sub-note ok';
      toast('Subscribed! 🔔');
    }
  } catch(e){ toast('Subscribe failed: '+e.message); console.error(e); }
}

async function sendPush() {
  const title=document.getElementById('p-title').value.trim();
  const body =document.getElementById('p-body').value.trim();
  if(!title||!body){ toast('Fill in title and body'); return; }
  try {
    const r=await safeFetch('/api/push/send',{
      method:'POST',headers:{'Content-Type':'application/json'},
      credentials:'include',
      body:JSON.stringify({title,body,url:'/'}),
    });
    const d=await r.json();
    toast(`Sent to ${d.sent||0} device(s)`);
  } catch(e){ toast('Send failed: '+e.message); }
}

// ── Service Worker registration ────────────────────────────────────────────
if('serviceWorker' in navigator){
  navigator.serviceWorker.register('/sw.js',{scope:'/'})
    .then(reg=>{
      reg.pushManager.getSubscription().then(sub=>{
        const note=document.getElementById('sub-note');
        if(sub){
          note.textContent='✅ Subscribed';
          note.className='sub-note ok';
        } else {
          note.textContent='❌ Unsubscribed';
          note.className='sub-note';
        }
      });
    })
    .catch(err=>console.warn('SW reg failed:',err));
}

function copyWidgetCode() {
  // Note: this snippet contains NO secret material. The HMAC secret is
  // filled in by the user once when they paste the script into Scriptable;
  // it never appears in the served page, and only a per-request signature
  // derived from it travels over the wire.
  const code = `// Scriptable Widget for ZARA — NASA APOD Edition
// Configure your server URL and Widget HMAC Secret below.
// The secret is the value of WIDGET_HMAC_SECRET on the server. To rotate
// it, update the server env and re-paste this snippet with the new value.
const SERVER_URL = "${window.location.origin}";
const WIDGET_HMAC_SECRET = "REPLACE_WITH_WIDGET_HMAC_SECRET";

// ── Pure-JS SHA-256 + HMAC (no external deps; Scriptable has none) ───────────
// Adapted from the well-known public-domain implementations. ~80 lines.

function sha256(bytes) {
  const K = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
  ];
  function rotr(x,n){return (x>>>n)|(x<<(32-n))}
  let H=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
  // pad
  const l=bytes.length;
  const withBit=new Uint8Array(l+1+(l+9)|0);
  for(let i=0;i<l;i++) withBit[i]=bytes[i];
  withBit[l]=0x80;
  const bitLen=l*8;
  const dv=new DataView(withBit.buffer);
  dv.setUint32(withBit.length-4,bitLen>>>0);
  dv.setUint32(withBit.length-8,Math.floor(bitLen/0x100000000));
  const W=new Uint32Array(64);
  for(let i=0;i<withBit.length;i+=64){
    for(let t=0;t<16;t++) W[t]=dv.getUint32(i+t*4);
    for(let t=16;t<64;t++){
      const s0=rotr(W[t-15],7)^rotr(W[t-15],18)^(W[t-15]>>>3);
      const s1=rotr(W[t-2],17)^rotr(W[t-2],19)^(W[t-2]>>>10);
      W[t]=(W[t-16]+s0+W[t-7]+s1)|0;
    }
    let [a,b,c,d,e,f,g,h]=H;
    for(let t=0;t<64;t++){
      const S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
      const ch=(e&f)^(~e&g);
      const t1=(h+S1+ch+K[t]+W[t])|0;
      const S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
      const mj=(a&b)^(a&c)^(b&c);
      const t2=(S0+mj)|0;
      h=g;g=f;f=e;e=(d+t1)|0;d=c;c=b;b=a;a=(t1+t2)|0;
    }
    H=H.map((v,i)=>(v+[a,b,c,d,e,f,g,h][i])|0);
  }
  return H.map(h=>h.toString(16).padStart(8,"0")).join("");
}

function utf8(s){return new TextEncoder().encode(s);}
function hex2bytes(h){const u=new Uint8Array(h.length/2);for(let i=0;i<u.length;i++)u[i]=parseInt(h.substr(i*2,2),16);return u;}

function hmacSha256(keyBytes,msgBytes){
  let k=keyBytes;
  if(k.length>64){k=utf8(sha256(k));}
  if(k.length<64){const p=new Uint8Array(64);p.set(k);k=p;}
  const oKey=new Uint8Array(64),iKey=new Uint8Array(64);
  for(let i=0;i<64;i++){oKey[i]=k[i]^0x5c;iKey[i]=k[i]^0x36;}
  const inner=sha256(new Uint8Array([...iKey,...msgBytes]));
  return sha256(new Uint8Array([...oKey,...hex2bytes(inner)]));
}

async function signRequest(path) {
  const ts = Math.floor(Date.now() / 1000);
  const data = ts + ":" + path;
  const sig = hmacSha256(utf8(WIDGET_HMAC_SECRET), utf8(data));
  return { ts, sig };
}

async function fetchStats() {
  const path = "/api/stats";
  const { ts, sig } = await signRequest(path);
  const url = SERVER_URL + path + "?_=" + ts;
  const req = new Request(url);
  req.headers = { "X-Signature": sig, "X-Timestamp": String(ts) };
  try {
    const json = await req.loadJSON();
    return json;
  } catch (e) {
    return null;
  }
}

async function fetchApodImage(imgUrl) {
  try {
    const req = new Request(imgUrl);
    const img = await req.loadImage();
    return img;
  } catch (e) {
    return null;
  }
}

const stats = await fetchStats();
const widget = new ListWidget();
widget.setPadding(0, 0, 0, 0); // Correctly remove default padding via API

// ── NASA APOD background ──────────────────────────────────────────────────────
let bgLoaded = false;
if (stats && stats.apod_url) {
  const apodImg = await fetchApodImage(stats.apod_url);
  if (apodImg) {
    widget.backgroundImage = apodImg;
    bgLoaded = true;
  }
}

if (!bgLoaded) {
  const startColor = new Color("#0c0a09");
  const endColor = new Color("#1c1917");
  const gradient = new LinearGradient();
  gradient.colors = [startColor, endColor];
  gradient.locations = [0.0, 1.0];
  widget.backgroundGradient = gradient;
}

// Premium Vignette Overlay (flawless text legibility over any APOD image)
const overlay = widget.addStack();
overlay.layoutVertically();
overlay.backgroundColor = new Color("#050505", 0.55); // Rich obsidian glass overlay
overlay.setPadding(12, 12, 12, 12);

// ── Header Row ─────────────────────────────────────────────────────────────
const headerRow = overlay.addStack();
headerRow.layoutHorizontally();
headerRow.centerAlignContent();

const logoText = headerRow.addText("ZARA");
logoText.textColor = new Color("#ffffff");
logoText.font = Font.boldSystemFont(13);

headerRow.addSpacer();

// Status Capsule
const statusCapsule = headerRow.addStack();
statusCapsule.cornerRadius = 8;
statusCapsule.setPadding(2, 6, 2, 6);
if (stats) {
  statusCapsule.backgroundColor = new Color("#10b981", 0.2);
  const dot = statusCapsule.addText("● ");
  dot.textColor = new Color("#10b981");
  dot.font = Font.systemFont(7);
  
  const timeStr = stats.time ? stats.time.substring(0, 5) : "";
  const syncText = statusCapsule.addText(timeStr);
  syncText.textColor = new Color("#34d399");
  syncText.font = Font.boldSystemFont(8);
} else {
  statusCapsule.backgroundColor = new Color("#ef4444", 0.2);
  const dot = statusCapsule.addText("● ");
  dot.textColor = new Color("#ef4444");
  dot.font = Font.systemFont(7);
  
  const syncText = statusCapsule.addText("OFFLINE");
  syncText.textColor = new Color("#f87171");
  syncText.font = Font.boldSystemFont(8);
}

overlay.addSpacer();

if (stats) {
  // ── Badges Row ────────────────────────────────────────────────────────────
  const badgesRow = overlay.addStack();
  badgesRow.layoutHorizontally();
  badgesRow.centerAlignContent();

  // Mode Capsule
  const modeCapsule = badgesRow.addStack();
  modeCapsule.backgroundColor = new Color("#ffffff", 0.12);
  modeCapsule.cornerRadius = 8;
  modeCapsule.setPadding(3, 7, 3, 7);
  const modeStr = stats.mode ? stats.mode.toUpperCase() : "FRIDAY";
  const modeIcon = modeStr === "FRIDAY" ? "🎬 " : (modeStr === "CASUAL" ? "💬 " : (modeStr === "HERMES" ? "🐙 " : "🧠 "));
  const modeText = modeCapsule.addText(modeIcon + modeStr);
  modeText.textColor = new Color("#ffffff");
  modeText.font = Font.boldSystemFont(8);

  badgesRow.addSpacer(6);

  // Voice Capsule
  const voiceCapsule = badgesRow.addStack();
  const isVoiceOn = stats.voice === "ON";
  voiceCapsule.backgroundColor = isVoiceOn ? new Color("#6366f1", 0.85) : new Color("#ffffff", 0.08);
  voiceCapsule.cornerRadius = 8;
  voiceCapsule.setPadding(3, 7, 3, 7);
  const voiceText = voiceCapsule.addText(isVoiceOn ? "🎙️ ON" : "📝 OFF");
  voiceText.textColor = new Color("#ffffff");
  voiceText.font = Font.boldSystemFont(8);

  overlay.addSpacer(8);

  // ── System Metrics Row ─────────────────────────────────────────────────────
  const metricsRow = overlay.addStack();
  metricsRow.layoutHorizontally();
  metricsRow.centerAlignContent();

  const battVal = stats.battery_pct !== undefined ? stats.battery_pct + "%" : "--";
  const battLabel = metricsRow.addText("🔋 " + battVal);
  battLabel.textColor = new Color("#f4f4f5");
  battLabel.font = Font.mediumSystemFont(9);

  metricsRow.addSpacer();

  const memVal = stats.memory_pct !== undefined ? stats.memory_pct + "%" : "--";
  const memLabel = metricsRow.addText("💾 " + memVal);
  memLabel.textColor = new Color("#f4f4f5");
  memLabel.font = Font.mediumSystemFont(9);

  metricsRow.addSpacer();

  let storageText = "N/A";
  if (stats.storage) {
    storageText = stats.storage.split("(")[0].trim();
  }
  const storageLabel = metricsRow.addText("📁 " + storageText);
  storageLabel.textColor = new Color("#f4f4f5");
  storageLabel.font = Font.mediumSystemFont(9);

  overlay.addSpacer(8);

  // ── Footer: APOD info or Uptime ────────────────────────────────────────────
  const footerRow = overlay.addStack();
  footerRow.layoutHorizontally();
  
  if (stats.apod_title) {
    const apodLine = footerRow.addText("🔭 " + stats.apod_title);
    apodLine.textColor = new Color("#c084fc");
    apodLine.font = Font.italicSystemFont(8);
    apodLine.lineLimit = 1;
    apodLine.minimumScaleFactor = 0.8;
  } else {
    let uptimeStr = "System active";
    if (stats.uptime) uptimeStr = stats.uptime.replace("up ", "⏱️ ");
    const uptimeLabel = footerRow.addText(uptimeStr);
    uptimeLabel.textColor = new Color("#a1a1aa");
    uptimeLabel.font = Font.systemFont(8);
  }

} else {
  // ── Offline view ─────────────────────────────────────────────────────────────
  const errorContainer = overlay.addStack();
  errorContainer.layoutVertically();
  errorContainer.setPadding(8, 0, 8, 0);
  
  const errorText = errorContainer.addText("ZARA Unreachable");
  errorText.textColor = new Color("#f87171");
  errorText.font = Font.boldSystemFont(12);
  
  errorContainer.addSpacer(2);
  
  const errorSub = errorContainer.addText("Check Termux status.");
  errorSub.textColor = new Color("#a1a1aa");
  errorSub.font = Font.systemFont(9);
}

if (!config.runsInWidget) {
  await widget.presentSmall();
}

Script.setWidget(widget);
Script.complete();`;

  copyToClipboard(code).then(() => {
    toast('📋 Widget script copied!');
  }).catch(err => {
    toast('❌ Copy failed: ' + err.message);
  });
}


function copyToClipboard(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text);
  } else {
    return new Promise((resolve, reject) => {
      try {
        const textArea = document.createElement("textarea");
        textArea.value = text;
        textArea.style.top = "0";
        textArea.style.left = "0";
        textArea.style.position = "fixed";
        textArea.style.opacity = "0";
        document.body.appendChild(textArea);
        textArea.focus();
        textArea.select();
        const successful = document.execCommand('copy');
        document.body.removeChild(textArea);
        if (successful) {
          resolve();
        } else {
          reject(new Error('Copy action not permitted'));
        }
      } catch (err) {
        reject(err);
      }
    });
  }
}
</script>
</body>
</html>"""

# ── Service Worker ────────────────────────────────────────────────────────────

_SW_JS = """\
const CACHE='zara-v2';

self.addEventListener('install',e=>{
  e.waitUntil(self.skipWaiting());
});

self.addEventListener('activate',e=>{
  e.waitUntil(
    caches.keys()
      .then(keys=>Promise.all(keys.filter(k=>k!==CACHE).map(k=>caches.delete(k))))
      .then(()=>self.clients.claim())
  );
});

self.addEventListener('fetch',e=>{
  if(e.request.method!=='GET') return;
  e.respondWith(fetch(e.request).catch(()=>caches.match(e.request)));
});

self.addEventListener('push',e=>{
  let data={title:'Zara',body:'New message',url:'/'};
  try{ data={...data,...e.data.json()}; }catch{}
  e.waitUntil(
    self.registration.showNotification(data.title,{
      body:data.body,
      icon:'/icon-192.png',
      badge:'/icon-192.png',
      data:{url:data.url||'/'},
      vibrate:[100,50,100],
    })
  );
});

self.addEventListener('notificationclick',e=>{
  e.notification.close();
  const url=e.notification.data?.url||'/';
  e.waitUntil(
    clients.matchAll({type:'window',includeUncontrolled:true}).then(all=>{
      for(const c of all){
        if(c.url.includes(self.location.origin)&&'focus' in c) return c.focus();
      }
      return clients.openWindow(url);
    })
  );
});
"""

# ── PWA manifest ──────────────────────────────────────────────────────────────

_MANIFEST = {
    "name":             "Zara Dashboard",
    "short_name":       "Zara",
    "description":      "Personal AI assistant dashboard",
    "start_url":        "/",
    "display":          "standalone",
    "background_color": "#0d0d14",
    "theme_color":      "#0d0d14",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
    ],
}

# Minimal 1×1 transparent PNG as icon fallback (base64)
_ICON_PNG_B64 = (
    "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7goCwD/4DD8UbQSQRT4BEEzCPxJMAh7Ytp1MJimlGGPTNNesWbN00eIJ48fXVtXUxeNcibLSsty/7d69++jRozt36VxcWsqDoLikBGMc1i9MxRPMMACA5G2HicFCyQTTNJXctUOhydsdyiYThKRUlFKp5KqVK++66+/vvPeuVIphYpp2PB43DKNf377Hjj32Zz87t1PXrtzzIVvjVyGElVZciFD7Phfh04gANA73AfkEEH4OtTwBwE2niyIF3PMXL148ceLEl19+eePGjYTSiONwns0TLiwsHDx4cK9evfr07tO7T++ikuLO3brVxmsxJpiy/GqLeTf4gwig2RX6TiSAZs+/IwSQo16lEA8C0zTDao6hx3XN6jWfjv/0w/c+WLR4gRQCYVxYVJLOpLXWJxx/wqX/93+dO3cWnFPGwuzW7ROA1I12J5hgghEm4JiWkJxSQgitra7+8P33P3j/g8lTJmeSace0Qs7WWvuuO3LkyD9ccdnQg0ZGYwVCSMuy2gig8TnbCGAPgGic0p2T0sWQfdkMw1i3bt3bb7/9ySefrFm5atmChQVWhBISSIHzJvSwmG2fPn2oYViWtf+A/Tt26FjWrmLQkMH7dOoEADwIMMn+XgMg0kA2spGWy87fDeS/3UgppXV9ZRK6ctmy559/7rPxn30za2a7du244FLITDLTpWuXs886++STT+7dty+hRGudSqVsy0II16/6RU7VMiuNgJFWGgFoVe/xxQQAJGisAeVViFRKSqViRYVuKlO7eeu7b7/z7AvPVVZW2ZYFAAihjOvazO7Zs8eIESMOP/zwIcOGmaYppLAsKxBCguJSGobBpfqfIgBqWEKKbHiVQlprSihlVHABAOHqfv78eevWrZs9e+YLL7zgul5ZaZnneelM5sADDjj3rHNOPfWUWCxWl0hBKJtar/OazdFTKNekZkpgIkVRWJ9SUkQc2w5FQVasWPnaK6+M/+jDFUuX+b5PKTMM5mXcIAgqOnY46/yf/fzCC7r17A55gk4KNRBAk5lozwshbSMAgP8FAkAISaUYZQDABQepEEKMskWLF916661TpkzBGCs/MGTWchJWJsn2JgIAyKQzodUoCIKi4qJMOlNQVDjqsENHHHzQMcccs88+++R8cRqAK2nbNgC4rpufRLPTCSCc60PhHa1VztYspfrs00+feuqpadOmmabJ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U4mEaZrRggLf9wnB0cKYlqouHu/SpctRRx996mmnd+rUqWOHjlproZTPOQBA0hN55cFROLl7aSNin37hz4756Qm33nLLSy+95IrATbkzvp4xeOCQRs86b/psFFbbyrBmpUWrft/aqCraql/vgRBCci4sw9y8ceOH738QeH4sFhNBUBePxwpixx1/fEl5uRKK4IaEASFEyOo/MpRSnudxwUvLyn71218ef/xxixcvWb9mDWVsv/3281IZTAii5OEH7vv73X8ngIqKimprajHBQ4eOuOiiXwwbMQIzqhAgpYWU9YGO214HN/FbbAfZ7DkpsK+jdmTR/G9ffPmVTz75hCBsmkYikbjo17/67f9dUlZW5mXSpmlqBL7vk/oKUACw49faFchdO5z9iQbLdJ57+V9fT54qAt7/gH1PPPF4z09Rqk2LgKb5dw0AgIgCCHggJFfcf/fdtydNmrh67aozzjxt3377aS3DOl278QYb8ANq7eYmIK01YyydTvu+Hxbj3OnNVFJKhAjGKOuyzirO/uH3v+/Ysf3HH380ceJE23YQwSww33nnHctxLrroF8MPGimlxN83IggjnM6kbdtGjIHSCKNMKvX6q6/dc/c9VVVVfuAzypLJpG3bJcUl1TXViUSie5euZ5xxxkmnnNyzZ8/i0nKEkEZIcNnIpJmXKCfr+0oiiFfXIoz//Ne/HHXMmBdffum1116rravDFCmxs1a1Px72egJgjAkpOA/mzJy1dMkSJRXW4DiReG3t/vvuN3bsWBkEUiNMqQZAGIXan1LKnMFkZyFXa2w7fwsASipsIDfldejYoUOnDiABCPBMwEwDMDz1+JMPP/ywklnRleKS4p/+9KeX//kv5WXlUsnQnym1FoJrJZrM/lpr+K470vW+jvwVaywWI6A3rl8/7q5xE7/40opEqMFc173o17/64x//iClVMqszqhGYpilavY398bBw4cIXXnjBdV3LNi78+c979egRSpVRQvJFNHP9gRFIiZRSAGrLpg2mxZKp+CeffNKjR3eluZaKkr3+HYG84ZfJZKLRqBAi4MH3nnC3CyyFAgoE43xDstDqwt/8evDQIRs3b54zZ06sqJAYLFoYe+s/b61YsWLc3XcNGzFS8uB7X9U0Te77kgvDMOqqa++5557XXnvV933bNDEAo8y2LCVEvLauY4eOgwYNOu300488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qkePHjNnXnneT38CoGK243hOwHDUdv1vs/1A1K7c8o3HfMPqv4I0GACAgVJKcSE0jULDbK6r27hx04YN6997d86ypSuy2Ww4HG5qSTDGAQBMcSFUPB4vLy/fUVktpTA1nTH2pz89U1VV8+tf/7pXr16u67Q0Jf7y7POzZ88O7H3TNMvLyzVNKy8vnzFjxhFHHFFaWtrB47EHXZWjI4YAgFziXC7xP39u59kfARJh4NwxdZ0xBrA0Q9YJJ5301xdeAAA0NDXW1dd379kjomI7uV/2SDraOvkLZ/eLDSMmhM95z969zjjjjLvuvBNrNB6PL1++/E9PP335VVdiTJACjHNqhoTvQ4CEgkApghGGAXodZIxDTCCEwU0U2P2aIoQCgAYOHHTLLbdcffXVjmOHzVB1TfXMmTOfffbZ4uJix3E008AIp7KZaDRqSCi4HD9+/J/+9CchhYGJUgAhkg6o54MgXys7kIQ5UsndveTuX31v9+eD+gSg6zpAcPEnCzZv3kwIDeoJCaEhy+ratYxxZplmOp0WUkopPvjgg6qqqqKiIte1AQAnnnRSaWlpU0sCYw12wrfgOA4hFBHkeR4A8q233lq+fHkoHIYQ9uzR45xzzgmHIg5zmBTCF20sz/vPDyOVwgglk8l33303mUxSTSMInXTiSZFIJGtnme9zj+kWVfvacRcKhwXnAABKyBtvvDFv3jzf913X/cHJ3z/66KmaRhOJRDwez2ZtitGTTz31yKN/wAiVl5f16dt38uTJU6dOPezww3zHgUrmlrfv4/1W/f/fK5lsNhqPYwjrq2s3bNjwj3/8Y9GiRY7tpVIZz3Hj8bgZCveJF3TrVl5SUlJe3qPfgP49evQIhUK33n7His9We56nW6ZU6vXXX9+6det11103YcKEoqLCc889V9NoU1Pzhg0bWlpakskk53zFihVz584dP378tddeO3DgwG//8HsgCADgOK4QHCKglBo7dsyRkye/++67sKnxizVrho8YLr511H1PzCulFNF1z7a5lMccO+3tt99euHhRWVk3x3FeeOGFU04/rVfPntl01jBMx3Uo1bgESCkphVIIIYQwlkJhjESrwfEVS74N2vOoo466+uqrf/vbO3RdV67aunXrQw899NBDDzHGOePUpJZlBsEzQunAAQO6lpSmky2KKIQQIdixnYodFd26d2+zbA5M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yNq1a0eMHBGJhL/8codjO47rNje3AAA0jTLOdF2PxQqVUp+vXj3n/bl3/vaumTNnLl++PKi8Rwj9H0QAbSs1QxgTjF9+5eUbbrghyBKprKobPvKQW269/fbf3nnGD3/Ub8DAdmCz1gI+CVE+CpsEqLmpqbi46Nhjp1111ZU9e/ZMJpMAgKydFZw/+thj111/fXNLSzgc0jQNI5RJp33fz6TTPvMt0/yOsocRJRpjvKioKGxGE4mWFSuWM99H+7/SFWPk+z6lRArJpUynM8cdd9zw4SN83zcMQ6faJ/M/qaysNChNNidgLslNgQApiPkIIYzxwkXzP/nkY8OAu6H9yi9/yxPOhed5QwYPuf32O+IFceb7hNI33njj1VdficVignPOeVBMAyEaNmxELFbQWikJIISVlVUbN20CSqIAi+KALJqDWgEAAJKJRG1tjc98jJDgIkCDiEajQXqPUoozf8EnHzU3N2FMfN/HGB83Y0b//v2bEy26aUQiEX/nwor27TJrZwilLS3NmzdvZpwTSm07e9xxxw8fMTyVTPu+jyDMla58zbnsG27EQkoAACWUMYYxam5umDN3tuvZUvLCwtjUqVM006CGHlQ+50JS+4JsYOcnb8cekVbIBEB269Zl67bNN95404cffigEH3nIyHvvv/+mW2457YzT+vfvf9TRU6cec/TPfn7hoWPGhKNxCVBTS3NzIqUgKiwulQC8Nevdn5z/08cff7wp0bILANx3j2lzIEXX9ccef/y2W29raGgoLC5yfK933+7X3nD9pMmTC4tLXV902Ohha9sFO8gKR4VSru/0H9j/gp9fgDWcSCcMy8AahgTMnvPuLbfd1NBUjzWctlO2ZysoEYWYYq44JEAiKdE+YyvaQ3Fd1/f97t3LNY06trNly1apFCbkQCokTdMAgpFY9Idn/0gpJaU0TG316s/fePN1TBChGACA8yj0lFSpTFoztGnTjhVCVlTUx2IxhFEusy7owJ0XXSvQqlJKKUrJcccdd+y0Y5tbWighmqY99dRTH3/ysVQKYRTwl3DBx48fX1payrngnCulCMYNjQ3btm4F8oCO0UHqAgqws4WUvu/X1NQGnDuJZJJoRCrl+z4G0HdcSzck56++8gqECCPk+7KwsHDylCkYIaWU73GsUV3XGc+Bpu206biuG7Ksjz/+WCkVCUeam5v69+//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"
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
        f"const VAPID_PUBLIC = {json.dumps(_vapid_public or '')};\n"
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


_FONTS_CSS = """/* Outfit and Fira Code, served from this machine instead of
 * fonts.googleapis.com: the dashboard then styles correctly with no
 * internet, and opening it tells Google nothing about who or when.
 *
 * These are variable fonts, so every weight below points at the same
 * file — the font-weight descriptor is what selects the wght axis.
 * That is how Google serves them too; only the URLs changed.
 *
 * Both are SIL Open Font License 1.1. See /fonts/OFL-Outfit.txt and
 * /fonts/OFL-FiraCode.txt.
 */

@font-face {
  font-family: 'Fira Code';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url(/fonts/FiraCode-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Fira Code';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url(/fonts/FiraCode-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Fira Code';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url(/fonts/FiraCode-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Fira Code';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url(/fonts/FiraCode-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 300;
  font-display: swap;
  src: url(/fonts/Outfit-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 300;
  font-display: swap;
  src: url(/fonts/Outfit-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url(/fonts/Outfit-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url(/fonts/Outfit-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url(/fonts/Outfit-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url(/fonts/Outfit-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url(/fonts/Outfit-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url(/fonts/Outfit-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url(/fonts/Outfit-latin-ext.woff2) format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Outfit';
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url(/fonts/Outfit-latin.woff2) format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
}
"""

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
    if not _vapid_public:
        return web.json_response({"error": "VAPID not initialised"}, status=503)
    return web.json_response({"publicKey": _vapid_public})


# ── API: push subscribe ───────────────────────────────────────────────────────

async def api_push_subscribe(request: web.Request) -> web.Response:
    try:
        sub = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)
    endpoint = sub.get("endpoint")
    if not endpoint:
        return web.json_response({"error": "missing endpoint"}, status=400)
    global _push_subs
    # Replace existing subscription for the same endpoint
    _push_subs = [s for s in _push_subs if s.get("endpoint") != endpoint]
    _push_subs.append(sub)
    _save_subs(_push_subs)
    logger.info(f"Push subscription registered: {endpoint[:70]}")
    return web.json_response({"status": "ok", "subscriptions": len(_push_subs)})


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

    global _push_subs

    if not _push_subs:
        return web.json_response({"status": "ok", "sent": 0,
                                   "note": "no subscriptions registered"})

    sent = 0
    expired: List[str] = []   # None → gone, purge
    for sub in list(_push_subs):
        result = await _send_push_to_sub(sub, payload)
        if result is True:
            sent += 1
        elif result is None:
            # 404/410 — subscription expired, safe to remove permanently
            expired.append(sub.get("endpoint", ""))
        # result is False → transient failure, keep the subscription

    if expired:
        _push_subs = [s for s in _push_subs if s.get("endpoint") not in expired]
        _save_subs(_push_subs)
        logger.info(f"Removed {len(expired)} expired push subscription(s)")

    return web.json_response({"status": "ok", "sent": sent,
                               "total": len(_push_subs) + len(expired)})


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

    global _push_subs
    _push_subs = _load_subs()
    logger.info(f"Loaded {len(_push_subs)} push subscription(s)")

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
    if _vapid_public:
        print(f"🔑 VAPID public:   {_vapid_public[:30]}…")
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
