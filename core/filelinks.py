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
import os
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


#: Types worth RENDERING rather than downloading. A .html download link is
#: useless on a phone — it saves a file the user then cannot open. These get
#: an extra /p/<token> link that serves inline.
#:
#: Everything else (.zip, .cbz, .csv, .py) stays download-only: there is
#: nothing to look at, and a browser would either save it anyway or show
#: garbage.
PREVIEWABLE = {
    ".html", ".htm", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf",
}

#: Below this, a file is a stub, not an artifact worth an extra link. Owner
#: asked for previews on real deliverables, not on "small things"; a 200-byte
#: placeholder html is noise in the chat.
_MIN_PREVIEW_BYTES = 512

#: Served inline, so the browser is being told to execute whatever this is.
#: The sensitive-path guard in resolve() already applies (same token store),
#: but inline rendering is a strictly bigger capability than download, so
#: previews are limited to types we chose deliberately above.
_INLINE_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}


def is_previewable(path) -> bool:
    """Is this worth a render link on top of the download link?"""
    try:
        p = Path(path)
        if p.suffix.lower() not in PREVIEWABLE:
            return False
        if _is_sensitive(p):
            return False
        return p.is_file() and p.stat().st_size >= _MIN_PREVIEW_BYTES
    except Exception:  # noqa: BLE001
        return False


def content_type_for(path) -> Optional[str]:
    """Inline Content-Type, or None if this must not be served inline."""
    return _INLINE_TYPES.get(Path(path).suffix.lower())


#: Artifacts are served from the AGENT host, not the PWA host. Both tunnel
#: to this Pi, but they are different origins: PUBLIC_BASE_URL
#: (example.com -> :8090) is the PWA, and a page Zara authors has no
#: business sharing an origin with a dashboard behind a passkey login.
ARTIFACT_BASE_URL = os.environ.get(
    "ZARA_ARTIFACT_BASE_URL", "https://example.com").rstrip("/")


def artifact_url(token: str) -> str:
    return f"{ARTIFACT_BASE_URL}/a/{token}"


#: Readable artifact tokens: "<slug>-<random>".
#:
#: The bare 32-char token is correct and unshareable-looking —
#: /p/X7jYgQqD0chhkyGcItJ4MfemuIXMGw2U tells a human nothing and reads as
#: spam next to a real link. But the token IS the secret here (a tapped
#: link cannot send a header), so a clean /a/portfolio would be guessable
#: by anyone who knows what Zara builds.
#:
#: So: keep the entropy, prepend meaning. 12 chars of lowercase+digits is
#: ~62 bits — far past guessing, and paired with DOWNLOAD_LINK_TTL_H the
#: window is small anyway. The slug carries no authority; it is there for
#: the human reading the URL.
_SLUG_ALPHABET = "abcdefghijkmnopqrstuvwxyz23456789"   # no l/1/0/o
_SLUG_RANDOM_LEN = 12


def _slugify(path) -> str:
    stem = Path(path).stem.lower()
    out, prev_dash = [], False
    for ch in stem:
        if ch.isalnum():
            out.append(ch); prev_dash = False
        elif not prev_dash:
            out.append("-"); prev_dash = True
    return ("".join(out).strip("-") or "artifact")[:28]


def artifact(path, ttl_hours=None, slug: Optional[str] = None):
    """Register ``path`` and return a readable URL on the agent host.

    The URL looks like
        https://example.com/a/portfolio-h7k2m9qx4d3f
    instead of a bare 32-char blob, so it survives being pasted into a chat
    without looking like something you should not click.
    """
    if not is_previewable(path):
        return None
    name = _slugify(slug or path)
    suffix = "".join(secrets.choice(_SLUG_ALPHABET)
                     for _ in range(_SLUG_RANDOM_LEN))
    token = register(path, ttl_hours=ttl_hours, token=f"{name}-{suffix}")
    return artifact_url(token) if token else None


def preview_url(token: str) -> str:
    return f"{PUBLIC_BASE_URL}/p/{token}"


def preview(path, ttl_hours: Optional[float] = None) -> Optional[str]:
    """Register ``path`` and return a URL that RENDERS it, or None when the
    file is not a previewable artifact."""
    if not is_previewable(path):
        return None
    token = register(path, ttl_hours=ttl_hours)
    return preview_url(token) if token else None


def public_url(token: str) -> str:
    return f"{PUBLIC_BASE_URL}/dl/{token}"


def register(path, ttl_hours: Optional[float] = None,
             token: Optional[str] = None) -> Optional[str]:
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
    token = token or secrets.token_urlsafe(24)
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
