#!/usr/bin/env python3
"""heal_gate — consume Owner's bare y/n on a pending zara-healer ask.

The healer (its own systemd service) detects a failure it cannot safely
auto-fix, writes ONE pending ask file, and pages him on Mila. His reply
lands in his chat with Zara — and a bare 'y' must become an approval, not
a message she has to interpret. So this gate sits at the very top of
handle_user_message, in the same position and with the same bargain as the
write gates: a pending ask consumes a BARE reply, nothing else. A sentence
that merely contains 'yes' reaches Zara as a message.

The gate itself never runs the patch flow: it stamps approved=True into
the ask file and the healer's next cycle (it ticks every 60s) picks it up.
One writer per file, one runner per fix — and the restart at the end of a
successful heal is done by the healer, because a process cannot restart
the process it is running inside.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

ASK_TTL_SECONDS = int(os.environ.get("ZARA_HEALER_ASK_TTL", "1800"))

_BARE_YES = {"y", "yes", "yeah", "ya", "ha", "haan", "haanji", "ok", "okk"}
_BARE_NO = {"n", "no", "nope", "nah", "nahi", "nahin", "nai", "cancel"}


def default_asks_path() -> str:
    base = os.environ.get("AGENT_DATA_DIR") or str(Path.home() / ".agent_data")
    return str(Path(base) / "heal_pending.json")


def write_ask(asks_path: str, *, signature: str, summary: str,
              record: dict) -> None:
    p = Path(asks_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "ts": time.time(), "signature": signature,
        "summary": summary, "record": record,
    }, ensure_ascii=False))


def read_pending(asks_path: str) -> dict | None:
    """The ask if one is alive (exists, unexpired, not already done). An
    expired ask is deleted, not retried."""
    try:
        ask = json.loads(Path(asks_path).read_text())
    except Exception:                                        # noqa: BLE001
        return None
    if not isinstance(ask, dict) or ask.get("done"):
        return None
    try:
        if time.time() - float(ask.get("ts", 0)) <= ASK_TTL_SECONDS:
            return ask
    except (TypeError, ValueError):
        pass
    _clear(asks_path)
    return None


def _clear(asks_path: str) -> None:
    try:
        Path(asks_path).unlink()
    except OSError:
        pass


def _consume(asks_path: str) -> None:
    _clear(asks_path)
    logger.info("heal_gate: pending ask consumed")


def consume_reply(asks_path: str, text: str) -> str | None:
    """'approved' | 'declined' | None. Only a BARE reply counts — the ask
    explicitly says 'reply y to approve', so a sentence that merely
    contains yes is a message for Zara, not an approval."""
    ask = read_pending(asks_path)
    if ask is None:
        return None
    t = (text or "").strip().strip("!.,?").strip().lower()
    if t in _BARE_YES:
        _consume(asks_path)
        return "approved"
    if t in _BARE_NO:
        _consume(asks_path)
        return "declined"
    return None