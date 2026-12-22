"""Notification history, mode and push subscriptions: in memory and on disk."""

import json
from typing import Dict, List
from zara_server_app.config import _MODE_FILE, _NOTIFS_FILE, _SUBS_FILE, logger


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

# ── In-memory state ───────────────────────────────────────────────────────────
_mode_state:    Dict        = {"mode": "friday"}
_push_subs:     List[Dict]  = []   # Web Push subscriptions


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
