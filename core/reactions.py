"""core/reactions.py — learn Owner's taste from his message reactions.

When Owner reacts to a message (👍 ❤️ 🔥 / 👎 …), that's a cheap, honest
preference signal. Zara captures it SILENTLY (no reply, no action) into a
small log, classifies it like/dislike by emoji, and the gateway feeds the
most recent signals back into her context so they shape future replies —
"learn and use later", never an immediate trigger.

Pure stdlib. Bounded log (keeps the last N). Never raises into the
Telethon handler.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_PREFS_PATH = Path.home() / ".agent_data" / "reaction_prefs.md"
_MAX_LINES = 300

# Rough sentiment by emoji — enough to tag a signal like/dislike.
_POSITIVE = set("👍❤️🔥😍🥰😘💯✨🎉👏🙌😄😁🤩💖💕")
_NEGATIVE = set("👎😡🤬💩😠😤🙄😒❌")


def classify(emoji: str) -> str:
    if not emoji:
        return "neutral"
    if any(ch in _POSITIVE for ch in emoji):
        return "like"
    if any(ch in _NEGATIVE for ch in emoji):
        return "dislike"
    return "neutral"


def record_reaction(emoji: str, message_text: str) -> bool:
    """Append a dated reaction-preference line. Trims the log to the last
    _MAX_LINES. Returns True on success."""
    snippet = " ".join((message_text or "").split())[:160]
    if not emoji:
        return False
    sentiment = classify(emoji)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"- [{stamp}] Owner reacted {emoji} ({sentiment}) to: \"{snippet}\"\n"
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing = ""
        if _PREFS_PATH.exists():
            existing = _PREFS_PATH.read_text(encoding="utf-8")
        lines = (existing + line).splitlines(keepends=True)[-_MAX_LINES:]
        _PREFS_PATH.write_text("".join(lines), encoding="utf-8")
        logger.info("reaction recorded: %s (%s)", emoji, sentiment)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("record_reaction failed: %s", e)
        return False


def recent_reaction_prefs(limit: int = 8) -> str:
    """The last `limit` reaction signals, newest last. '' if none."""
    try:
        if _PREFS_PATH.exists():
            lines = [l for l in _PREFS_PATH.read_text(encoding="utf-8").splitlines()
                     if l.strip()]
            return "\n".join(lines[-limit:])
    except Exception as e:  # noqa: BLE001
        logger.debug("recent_reaction_prefs failed: %s", e)
    return ""
