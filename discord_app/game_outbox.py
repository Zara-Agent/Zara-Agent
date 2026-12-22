"""Delivering pings written by the in-game brain."""

from __future__ import annotations

import asyncio
import os
from core.config import DISCORD_OWNER_ID
from pathlib import Path
from discord_app.state import _clients, logger
from discord_app.messaging import _find_channel, _send


# ── Zara-Craft → Discord ping bridge ─────────────────────────────────────────
# The in-game brain (zara_server.py, a separate process) can't touch the bot's
# discord client, so when Owner asks her in-game to ping him she appends a line
# to this outbox file; we tail it and DM him. Start at EOF so a restart doesn't
# replay stale pings.
_GAME_OUTBOX = Path(os.path.expanduser("~/.zara_game_outbox.jsonl"))
_game_outbox_pos = None  # byte offset into the outbox; None = uninitialised


async def _deliver_game_ping(text: str):
    """Surface a ping that originated inside Zara-Craft — both as a DM to
    Owner and in the #zara-craft channel, so he sees it wherever he is."""
    client = _clients.get("zara")
    if client is None:
        return
    body = f"🎮 *from Zara-Craft* — {text}"
    # 1. DM Owner (direct notification)
    if DISCORD_OWNER_ID:
        try:
            uid = int(DISCORD_OWNER_ID)
            user = client.get_user(uid) or await client.fetch_user(uid)
            dm = user.dm_channel or await user.create_dm()
            await _send(dm, body)
        except Exception as e:  # noqa: BLE001
            logger.warning("game ping DM failed: %s", e)
    # 2. Post in the #zara-craft channel
    try:
        ch = _find_channel(client, "zara-craft")
        if ch is not None:
            await _send(ch, body)
    except Exception as e:  # noqa: BLE001
        logger.warning("game ping channel post failed: %s", e)


async def _game_outbox_poll():
    """Tail the in-game ping outbox and DM each new line to Owner.

    We deliver only pings whose timestamp is after this process started, so
    a restart never replays stale pings — but a brand-new ping in a
    freshly-created file (the common case) still goes through. A byte offset
    avoids re-reading lines we've already seen.
    """
    global _game_outbox_pos
    import json as _json
    import datetime as _dt
    start_ts = _dt.datetime.now().isoformat()
    await asyncio.sleep(20)  # let the clients connect first
    while True:
        try:
            if _GAME_OUTBOX.exists():
                size = _GAME_OUTBOX.stat().st_size
                if _game_outbox_pos is None or _game_outbox_pos > size:
                    _game_outbox_pos = 0  # first run / truncation → read, time-filter
                if size > _game_outbox_pos:
                    with _GAME_OUTBOX.open("r", encoding="utf-8") as f:
                        f.seek(_game_outbox_pos)
                        chunk = f.read()
                        _game_outbox_pos = f.tell()
                    for line in chunk.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = _json.loads(line)
                            txt = (obj.get("text") or "").strip()
                            ts = obj.get("ts") or ""
                        except Exception:  # noqa: BLE001
                            txt, ts = line, ""
                        # skip pings created before this process started
                        if ts and ts < start_ts:
                            continue
                        if txt:
                            await _deliver_game_ping(txt)
            else:
                _game_outbox_pos = None
        except Exception as e:  # noqa: BLE001
            logger.warning("game outbox poll error: %s", e)
        await asyncio.sleep(4)
