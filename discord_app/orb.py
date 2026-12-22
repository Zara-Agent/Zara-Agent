"""The PC channel and relay to the orb."""

from __future__ import annotations

import os as _orb_os
from discord_app.messaging import _find_channel, _send
from discord_app.state import logger


ORB_HOST = _orb_os.environ.get("ORB_HOST", "192.168.0.2")
ORB_PORT = int(_orb_os.environ.get("ORB_PORT", "8077"))
_pc_webhook_url = ""


async def _ensure_pc_channel(client):
    """Create #pc + a webhook if missing; hand the webhook to the laptop orb.
    Needs Manage Channels + Manage Webhooks on the bot role."""
    global _pc_webhook_url
    try:
        import aiohttp
        ch = _find_channel(client, "pc")
        if ch is None:
            guild = client.guilds[0] if client.guilds else None
            if guild is None:
                return
            ch = await guild.create_text_channel("pc")
            logger.info("created #pc channel")
        try:
            hooks = await ch.webhooks()
            wh = next((h for h in hooks if h.name == "orb"), None) or \
                await ch.create_webhook(name="orb")
            _pc_webhook_url = wh.url
        except Exception as e:  # noqa: BLE001
            logger.warning("#pc webhook unavailable (need Manage Webhooks): %s", e)
        try:
            async with aiohttp.ClientSession() as s:
                await s.post(f"http://{ORB_HOST}:{ORB_PORT}/config",
                             json={"webhook_url": _pc_webhook_url},
                             timeout=aiohttp.ClientTimeout(total=8))
        except Exception as e:  # noqa: BLE001
            logger.info("orb /config not reachable yet (%s)", e)
        logger.info("#pc ready (orb bridge -> %s:%s)", ORB_HOST, ORB_PORT)
    except Exception as e:  # noqa: BLE001
        logger.warning("ensure #pc failed (need Manage Channels?): %s", e)


async def _relay_to_orb(channel, text):
    """Relay a #pc message to the laptop orb and post its reply back."""
    import aiohttp
    try:
        async with channel.typing():
            async with aiohttp.ClientSession() as s:
                async with s.post(
                        f"http://{ORB_HOST}:{ORB_PORT}/act",
                        json={"message": text, "webhook_url": _pc_webhook_url},
                        timeout=aiohttp.ClientTimeout(total=240)) as r:
                    data = await r.json()
        await _send(channel, data.get("reply") or "(no reply)")
    except Exception as e:  # noqa: BLE001
        await _send(channel,
                    f"⚠️ couldn't reach the laptop orb at {ORB_HOST}:{ORB_PORT} "
                    f"({type(e).__name__}). Is the orb running and on the same network?")
