"""Finding channels and clients, and sending replies and delegated results."""

from __future__ import annotations

import discord
import os
import os as _orb_os
import time
from pathlib import Path
from discord_app.state import _CANON2PET, _MAX, _clients, _state, logger


def _acting_client():
    """The Discord client of whichever agent is running this tool right now
    (Rhea's DM / file / embed leave from Rhea's account, not Zara's). Falls
    back to Zara's when the agent's bot is offline or nobody is delegated."""
    try:
        import agents.subagent_base as _sab
        pet = _CANON2PET.get(_sab._ACTIVE_AGENT.get() or "")
    except Exception:  # noqa: BLE001
        pet = None
    c = _clients.get(pet) if pet else None
    try:
        cid = _state.get("channel_id")
        if c is not None and c.is_ready() and (not cid or c.get_channel(cid) is not None):
            return c
    except Exception:  # noqa: BLE001
        pass
    return _clients.get("zara")


def _active_channel():
    cid = _state.get("channel_id")
    client = _acting_client()
    return client.get_channel(cid) if (client and cid) else None


async def _recent_history(channel, limit: int = 8, exclude_id=None) -> str:
    """Last few human/bot messages in a channel, oldest-first — used to give a
    sub-agent continuity (its 'previous messages') when it answers. Only the
    sitting still going on: same long-silence cut as the main chat."""
    rows = []
    try:
        async for m in channel.history(limit=limit + 1):
            if exclude_id and m.id == exclude_id:
                continue
            content = (m.content or "").strip()
            if not content:
                continue
            who = "you" if m.author.bot else (m.author.display_name or "Owner")
            rows.append(("assistant" if m.author.bot else "user",
                         f"{who}: {content}", m.created_at.timestamp()))
            if len(rows) >= limit:
                break
        rows.reverse()
        from core.config import ZARA_SESSION_GAP_HOURS
        from memory_layer.sessions import live_rows
        rows = live_rows(rows, now=time.time(),
                         gap_s=ZARA_SESSION_GAP_HOURS * 3600)
    except Exception:  # noqa: BLE001
        return ""
    return "\n".join(text for _, text, _ in rows)


# ── helpers ──────────────────────────────────────────────────────────────────
def _chunks(text: str):
    text = text or ""
    if not text:
        return []
    out, t = [], text
    while t:
        out.append(t[:_MAX])
        t = t[_MAX:]
    return out


async def _send(channel, text: str, files=None) -> bool:
    """Send text (chunked) + any file attachments to a Discord channel.
    Returns False if any part failed to send."""
    paths = [f for f in (files or []) if f and os.path.exists(f)]
    parts = _chunks(text) or ([""] if paths else [])
    ok = True
    for i, chunk in enumerate(parts):
        fobjs = []
        if i == 0 and paths:
            fobjs = [discord.File(p) for p in paths]
        try:
            await channel.send(content=(chunk or None), files=fobjs)
        except Exception as e:  # noqa: BLE001
            logger.warning("discord send failed: %s", e)
            ok = False
    return ok


async def _ensure_agent_reports_channel(client):
    """Create #agent-reports + a webhook if missing; save the webhook URL to
    AGENT_DATA_DIR so main_v2's cron ticks (team tasks, nightly applier,
    self-improve) can post reports here without a bot token.
    Needs Manage Channels + Manage Webhooks on the bot role."""
    try:
        ch = _find_channel(client, "agent-reports")
        if ch is None:
            guild = client.guilds[0] if client.guilds else None
            if guild is None:
                return
            ch = await guild.create_text_channel(
                "agent-reports",
                topic="Autonomous agent reports: team tasks, nightly job prep, self-improve",
            )
            logger.info("created #agent-reports channel")
        hooks = await ch.webhooks()
        wh = next((h for h in hooks if h.name == "zara-reports"), None) or \
            await ch.create_webhook(name="zara-reports")
        hook_file = Path(_orb_os.environ.get("AGENT_DATA_DIR", ".")) / "agent_reports_webhook.txt"
        hook_file.write_text(wh.url)
        logger.info("#agent-reports webhook ready (%s)", hook_file)
    except Exception as e:  # noqa: BLE001
        logger.warning("#agent-reports setup failed: %s", e)


def _find_channel(client, name: str):
    if client is None:
        return None
    for g in client.guilds:
        for ch in g.text_channels:
            if ch.name.lower() == name.lower():
                return ch
    return None


def _result_body(result) -> tuple[str, list]:
    """Build the text body (+ download links) and file list for a result."""
    body = (getattr(result, "output", "") or "(no output)")
    files = [f for f in (getattr(result, "files", None) or []) if os.path.exists(f)]
    links = []
    for f in files:
        try:
            from core import filelinks
            url = filelinks.share(f)
            if url:
                links.append(f"📎 {os.path.basename(f)} — {url}")
        except Exception:  # noqa: BLE001
            pass
    if links:
        body = (body + "\n\n" + "\n".join(links)).strip()
    return body, files


async def _deliver_via_bot(canonical, pet, result, saved_rel=None):
    """delegation_sink: when Zara delegates, post the agent's result via the
    AGENT'S own bot into the channel the request came from — so Rhea/Sia/…
    chime in as themselves. Falls back to Zara (framed) if the agent bot
    can't see the channel (e.g. a DM)."""
    cid = _state.get("channel_id")
    if not cid:
        return
    petkey = _CANON2PET.get(canonical, "zara")
    client = _clients.get(petkey)
    chan = client.get_channel(cid) if client else None
    framed = False
    if chan is None:  # agent bot not in that channel (DM, etc.) → Zara relays
        client = _clients.get("zara")
        chan = client.get_channel(cid) if client else None
        framed = True
    if chan is None:
        logger.warning("delegation sink: no channel %s for %s", cid, canonical)
        return
    body, files = _result_body(result)
    if framed:
        body = f"**{pet}:** {body}"
    await _send(chan, body, files=files)
