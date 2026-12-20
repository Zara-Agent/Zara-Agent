"""Tell zara-cloud that Zara is alive, and fold its chat into her memory.

Copy this to tools/cloud_heartbeat.py on the Pi and start it next to the other
background tasks in main_v2.run():

    from tools.cloud_heartbeat import cloud_heartbeat_loop
    asyncio.create_task(cloud_heartbeat_loop(client, gw_memory_store))

It runs on Zara's own event loop on purpose: a separate timer would keep
beating while she was stuck. If the loop stalls or the process dies, the beats
stop and the Worker's cron raises the alert.

Needs ZARA_CLOUD_URL and ZARA_CLOUD_SECRET (the Worker's SHARED_SECRET) in the
environment, and does nothing without them.

Chat with the backup bot arrives every few minutes and goes through
store.append_turn with its original time. That call ignores an exact repeat, so
a lost ack only costs a second read. PII is redacted first, as the write gate
does for her normal turns.
"""
import asyncio
import logging
import os
from datetime import datetime

import aiohttp
from telethon.errors import TypeNotFoundError

logger = logging.getLogger(__name__)

BEAT_SECONDS = 60
TELEGRAM_TIMEOUT_SECONDS = 20
POST_TIMEOUT_SECONDS = 15
FOLD_EVERY_BEATS = 5
CLOUD_REPLY_PREFIX = "(from my cloud backup) "


async def telegram_ok(client) -> bool:
    """True if Telegram answers a real request, not just if a socket is open."""
    try:
        if not client.is_connected():
            return False
        await asyncio.wait_for(client.get_me(), TELEGRAM_TIMEOUT_SECONDS)
        return True
    except TypeNotFoundError as e:
        # Server sent a TLObject with unknown constructor ID (API layer mismatch).
        # This means Telegram IS responding - we just can't parse this specific type.
        # Treat as success since the connection is alive and working.
        logger.debug("cloud heartbeat: telegram responded with unknown type (layer mismatch): %s", e)
        return True
    except Exception as e:                                     # noqa: BLE001
        logger.warning("cloud heartbeat: telegram check failed: %s: %s", type(e).__name__, e)
        return False


async def send_beat(session, url: str, secret: str, tg_ok: bool) -> bool:
    try:
        async with session.post(
            f"{url.rstrip('/')}/pi/heartbeat",
            json={"tg_ok": tg_ok},
            headers={"X-Zara-Secret": secret},
        ) as resp:
            if resp.status != 200:
                logger.warning("cloud heartbeat: HTTP %s", resp.status)
            return resp.status == 200
    except Exception as e:                                     # noqa: BLE001
        logger.warning("cloud heartbeat: send failed: %s: %s", type(e).__name__, e)
        return False


def save_turns(store, turns) -> None:
    from memory_layer.pii import redact, scan

    for turn in turns:
        text = turn["content"]
        result = scan(text)
        if not result.clean:
            text = redact(text, result)
        if turn["role"] == "assistant":
            text = CLOUD_REPLY_PREFIX + text
        ts_iso = datetime.fromtimestamp(turn["ts"]).strftime("%Y-%m-%dT%H:%M:%S")
        store.append_turn(ts_iso[:10], ts_iso, turn["role"], text)


async def fold_cloud_chat(session, url: str, secret: str, store) -> int:
    """Save unread backup-bot chat, then ack it. Returns how many turns it saved."""
    base = url.rstrip("/")
    headers = {"X-Zara-Secret": secret}
    try:
        async with session.get(f"{base}/pi/journal", headers=headers) as resp:
            if resp.status != 200:
                logger.warning("cloud journal: read got HTTP %s", resp.status)
                return 0
            turns = (await resp.json())["turns"]
        if not turns:
            return 0
        await asyncio.to_thread(save_turns, store, turns)
        async with session.post(
            f"{base}/pi/journal/ack",
            json={"up_to_id": turns[-1]["id"]},
            headers=headers,
        ) as resp:
            if resp.status != 200:
                logger.warning("cloud journal: ack got HTTP %s", resp.status)
        logger.info("cloud journal: folded %d turn(s) into memory", len(turns))
        return len(turns)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("cloud journal: fold failed: %s: %s", type(e).__name__, e)
        return 0


async def cloud_heartbeat_loop(client, store=None) -> None:
    url = os.environ.get("ZARA_CLOUD_URL", "").strip()
    secret = os.environ.get("ZARA_CLOUD_SECRET", "").strip()
    if not url or not secret:
        logger.info("cloud heartbeat: off (ZARA_CLOUD_URL or ZARA_CLOUD_SECRET unset)")
        return

    timeout = aiohttp.ClientTimeout(total=POST_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        beats = 0
        while True:
            await send_beat(session, url, secret, await telegram_ok(client))
            if store is not None and beats % FOLD_EVERY_BEATS == 0:
                await fold_cloud_chat(session, url, secret, store)
            beats += 1
            await asyncio.sleep(BEAT_SECONDS)
