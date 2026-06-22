"""filelinks.py — tappable download links for files Zara/agents produce.

The problem this solves: ``send_file`` (telethon) only works over Telegram,
and only from the bot process. When Telegram is blocked (the India ban) or
Owner is on the PWA, a file an agent generates has no way to reach his phone.

A download LINK is just text, so it survives any channel: it appears in a
chat reply, rides the existing cloudflared tunnel, and a tap downloads the
file straight to the device.

This module is a tiny on-disk registry shared by TWO processes:
  - the bot (main_v2) REGISTERS a file → gets a token + URL,
  - the PWA server (zara_server) RESOLVES the token → streams the file.
So the store must live on disk (``~/.agent_data/dl_links.json``), not in memory.

SECURITY (hard rule 7 — memory/creds never cross the tunnel): a link makes a
file reachable over the public tunnel, so ``_is_sensitive`` REFUSES to share
the memory stores, credentials, git internals, and the agent's private dbs.
Tokens are unguessable and expire (config.DOWNLOAD_LINK_TTL_H).
"""
from __future__ import annotations

import json
import logging
import secrets
import time
from pathlib import Path
from typing import Optional

from core.config import DATA_DIR, PUBLIC_BASE_URL, DOWNLOAD_LINK_TTL_H

logger = logging.getLogger(__name__)

_STORE = Path(DATA_DIR) / "dl_links.json"

# Substrings that mark a path as too sensitive to expose over the tunnel.
# Matched against the RESOLVED absolute path (lowercased).
_SENSITIVE_MARKERS = (
    ".agent_env", "/.memory/", "/.memory\\", "zara_memory",
    "vectors.sqlite", "index.sqlite", "docs.sqlite", "memory.db",
    "cron.db", "hindsight.db", "intentions.db", "intentions.md",
    "/.git/", "\\.git\\", "agent_commits", ".session", "session.txt",
    "telethon", "credentials", "secret",
)


def _is_sensitive(path: Path) -> bool:
    p = str(path).lower()
    return any(m in p for m in _SENSITIVE_MARKERS)


def _load() -> dict:
    try:
        return json.loads(_STORE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(data: dict) -> None:
    try:
        _STORE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _STORE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(_STORE)
    except Exception as e:  # noqa: BLE001
        logger.warning("filelinks: could not persist store: %s", e)


def _prune(data: dict) -> dict:
    now = time.time()
    return {t: m for t, m in data.items()
            if m.get("expires", 0) > now and Path(m.get("path", "")).exists()}


def public_url(token: str) -> str:
    return f"{PUBLIC_BASE_URL}/dl/{token}"


def register(path, ttl_hours: Optional[float] = None) -> Optional[str]:
    """Register ``path`` for download and return its token, or None if the
    file is missing or too sensitive to share over the tunnel."""
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except Exception:
        pass
    if not p.exists() or not p.is_file():
        logger.warning("filelinks: refusing to share missing file %s", p)
        return None
    if _is_sensitive(p):
        logger.warning("filelinks: refusing to share sensitive path %s", p)
        return None
    ttl = float(ttl_hours if ttl_hours is not None else DOWNLOAD_LINK_TTL_H)
    token = secrets.token_urlsafe(24)
    data = _prune(_load())
    data[token] = {
        "path": str(p),
        "name": p.name,
        "expires": time.time() + ttl * 3600.0,
    }
    _save(data)
    return token


def share(path, ttl_hours: Optional[float] = None) -> Optional[str]:
    """Register ``path`` and return the public download URL, or None."""
    token = register(path, ttl_hours=ttl_hours)
    return public_url(token) if token else None


def resolve(token: str) -> Optional[Path]:
    """Return the file Path for a valid, unexpired token, else None.
    Used by the PWA's /dl/<token> endpoint."""
    if not token:
        return None
    data = _load()
    meta = data.get(token)
    if not meta:
        return None
    if meta.get("expires", 0) <= time.time():
        data.pop(token, None)
        _save(data)
        return None
    p = Path(meta.get("path", ""))
    if not p.exists() or not p.is_file() or _is_sensitive(p):
        return None
    return p
