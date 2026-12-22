"""Background loops: queued memes, heartbeat and GitHub alerts."""

import asyncio
from telegram_app.log import logger


async def _meme_to_zara_drain(client):
    """Forward memes King shares into Zara's OWN chat as real images.

    King's rule (2026-10-04): "only memes goes to her". She runs on a Telethon
    user session, so nothing but this client can post as her - a Bot API token
    cannot (AGENT_TOKEN -> 401; TELEMETRY_BOT_TOKEN is a different bot, Mila).

    Hermes stages the file on the Pi and appends
    {"file": <path>, "cap": <caption>, "chat_id": <id>} to
    /home/user/.agent_data/meme_to_zara.jsonl; this loop forwards it with
    client.send_file and rewrites the file with only the records that failed, so
    a failed send is retried and a successful one is consumed. Same shape as
    _gh_alert_drain.
    """
    import json as _json
    from pathlib import Path as _P
    q = _P("/home/user/.agent_data/meme_to_zara.jsonl")
    while True:
        try:
            if q.exists() and q.stat().st_size > 0:
                lines = q.read_text(encoding="utf-8").splitlines()
                kept = []
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec = _json.loads(ln)
                    except Exception:
                        continue
                    path = rec.get("file") or ""
                    chat = int(rec.get("chat_id") or 123456789)
                    cap = rec.get("cap") or ""
                    try:
                        if not _P(path).exists():
                            logger.warning("meme_to_zara: missing file %s", path)
                            continue
                        await client.send_file(chat, path, caption=cap)
                        logger.info("meme_to_zara: sent %s to %s", path, chat)
                    except Exception as _e:
                        logger.warning("meme_to_zara send failed: %s", _e)
                        kept.append(ln)
                if kept:
                    q.write_text("\n".join(kept) + "\n", encoding="utf-8")
                else:
                    try:
                        q.unlink()
                    except Exception:
                        pass
        except Exception as _e:
            logger.warning("meme_to_zara tick error: %s", _e)
        await asyncio.sleep(15)


async def _heartbeat_loop():
    """Touch a heartbeat file every few minutes so the stack watchdog +
    the startup crash-recovery check can tell a real outage (stale file)
    from a quick manual restart (fresh file)."""
    import time as _t
    from pathlib import Path as _P
    hb = _P.home() / ".agent_data" / "bot_heartbeat"
    hb.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            hb.write_text(str(_t.time()), encoding="utf-8")
        except Exception:
            pass
        await asyncio.sleep(300)  # 5 min


async def _gh_alert_drain(client):
    """Drain GitHub-401 escalation records written by zara-discord.

    discord_bot.py appends to /home/user/.agent_data/gh_alerts.jsonl
    whenever a GitHub token fails 3+ times in an hour. This task reads
    each line, DMs Owner, and removes the consumed record. Cheap loop
    (every 15s); no work if the file is empty or missing.
    """
    import json as _json
    from pathlib import Path as _P
    p = _P("/home/user/.agent_data/gh_alerts.jsonl")
    while True:
        try:
            if p.exists() and p.stat().st_size > 0:
                # read all, then rewrite file with only unconsumed lines
                lines = p.read_text(encoding="utf-8").splitlines()
                kept: list[str] = []
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec = _json.loads(ln)
                    except Exception:
                        continue
                    msg = rec.get("msg")
                    if msg:
                        try:
                            await client.send_message(123456789, msg)
                        except Exception as _e:  # noqa: BLE001
                            logger.warning("gh alert dm failed: %s", _e)
                            kept.append(ln)  # retry next tick
                    # else drop the record (we already sent it)
                if kept:
                    p.write_text("\n".join(kept) + "\n", encoding="utf-8")
                else:
                    try:
                        p.unlink()
                    except Exception:
                        pass
        except Exception as _e:  # noqa: BLE001
            logger.warning("gh_alert_drain tick error: %s", _e)
        await asyncio.sleep(15)
