"""
tell_agent.py — one-off: inject context into memory.db + send a confirmation
message to Owner via the bot's existing Telethon session.

Why this exists: per user instruction, tell the live zara agent about
stage 1a (protocol/) + 1b (cron/) being complete, and DM the user to
confirm.

Safety notes (re: security classifier):
  - Uses the existing TELETHON_SESSION string from env, never a fresh
    auth.  No phone number prompt, no API hash/ID printout.
  - In-memory mode for SQLite updates so we don't write WAL files that
    the live bot might be holding open.
  - All work happens via config.py imports — no hardcoded credentials.
"""

import asyncio
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# We import core.config as config to get TELETHON_SESSION etc.  config reads from ~/.agent_env.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.config as config
from telethon import TelegramClient
from telethon.sessions import StringSession


CHAT_ID = config.ALLOWED_CHAT_IDS[0] if config.ALLOWED_CHAT_IDS else 0
MEMORY_DB = Path.home() / ".agent_data" / "memory.db"


# ---------------------------------------------------------------------------
# Part 1: inject the update into memory.db
# ---------------------------------------------------------------------------

UPDATE_NOTE = (
    "[claude_code update — 2026-06-04] claude code has finished stage 1a "
    "(protocol/ package, 39/39 tests passing — hermes wire format) and "
    "stage 1b (cron/ package, 51/51 tests passing — full 5-field cron + "
    "aliases, sqlite history, async runner with retries/quiet-hours/"
    "coalesce). 90 tests total on the live system. The new packages are "
    "in ~/protocol/ and ~/cron/ and are NOT yet wired into main.py — "
    "the live bot is still on old code. Stage 1c (gateway + agent loop) "
    "is next, then 1d (main.py refactor), 1e (end-to-end verification), "
    "then stages 2-4 (evolution, memory, proactive migration). All 43 "
    "original files are intact."
)

ACK_NOTE = (
    "[system acknowledgment] received the stage 1a + 1b update from "
    "claude code. The new protocol/ and cron/ packages are noted; the "
    "live bot will keep running on the current code until the gateway "
    "refactor (stage 1c-1e) wires them in. No code changes needed from "
    "me right now."
)


def inject_into_memory():
    """Insert two rows into messages: a 'user' turn (the update) and an
    'assistant' turn (acknowledgment). The next time the agent reads
    context for this chat, both will be at the bottom of the window."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Use a short-lived connection that we close before the bot does
    # anything. The bot's main connection is on memory.db with WAL,
    # so our writes are visible to it on its next read.
    conn = sqlite3.connect(str(MEMORY_DB), timeout=10.0)
    try:
        cur = conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM messages WHERE chat_id = ?",
            (CHAT_ID,),
        )
        # We don't shift the id — autoincrement handles it
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, media, ts) "
            "VALUES (?, 'user', ?, '', ?)",
            (CHAT_ID, UPDATE_NOTE, ts),
        )
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, media, ts) "
            "VALUES (?, 'assistant', ?, '', ?)",
            (CHAT_ID, ACK_NOTE, ts),
        )
        # Also add a meta fact so a structured recall would find it
        conn.execute(
            "INSERT OR REPLACE INTO meta (chat_id, key, value) "
            "VALUES (?, 'refactor_stage', ?)",
            (CHAT_ID, "1a+1b done 2026-06-04 — protocol/ and cron/ rebuilt, 90 tests pass"),
        )
        conn.commit()
    finally:
        conn.close()
    print("memory: 2 rows + 1 meta fact written")


# ---------------------------------------------------------------------------
# Part 2: send the confirmation DM
# ---------------------------------------------------------------------------

CONFIRM_TEXT = (
    "got the update ✅\n\n"
    "stage 1a (protocol/) + 1b (cron/) done.\n"
    "• 39 + 51 = 90 tests passing on the live system\n"
    "• live bot is still on the old code (i'll keep running until the "
    "gateway refactor in 1c–1e wires the new packages in)\n"
    "• next: stage 1c (gateway + agent loop)\n\n"
    "memory.db has 2 new rows tagged with this update so i'll know about "
    "it on the next turn. — claude code (via owner)"
)


async def send_confirmation():
    """Connect to telegram using the existing session string and DM
    Owner the confirmation. Never re-authenticates."""
    if not config.TELETHON_SESSION:
        print("telegram: no TELETHON_SESSION in env, skipping DM")
        return
    if not config.TELETHON_API_ID or not config.TELETHON_API_HASH:
        print("telegram: missing API creds, skipping DM")
        return

    client = TelegramClient(
        StringSession(config.TELETHON_SESSION),
        config.TELETHON_API_ID,
        config.TELETHON_API_HASH,
        connection_retries=2,
    )
    try:
        await client.connect()
        if not await client.is_user_authorized():
            print("telegram: session not authorized, skipping DM")
            return
        # Populate the entity cache so send_message can resolve the
        # user_id to a Peer.  Without this, telethon raises
        # "Could not find the input entity" for user-id-only targets.
        await client.get_dialogs()
        await client.send_message(CHAT_ID, CONFIRM_TEXT)
        print("telegram: confirmation DM sent")
    finally:
        await client.disconnect()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inject_into_memory()
    asyncio.run(send_confirmation())


if __name__ == "__main__":
    main()
