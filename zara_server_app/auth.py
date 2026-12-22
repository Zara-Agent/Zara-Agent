"""Sessions, widget signatures, rate limit and the auth middleware."""

import hashlib
import hmac
import secrets
import time
from typing import Dict, Optional
from zara_server_app.config import (
    SESSION_TTL,
    STATS_RATE_LIMIT,
    STATS_RATE_WINDOW,
    WEBHOOK_SECRET,
    WIDGET_HMAC_SECRET,
)
from collections import defaultdict, deque
from aiohttp import web


_stats_hits: Dict[str, "deque[float]"] = defaultdict(deque)
_sessions:      Dict        = {}   # token → expires_ts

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
