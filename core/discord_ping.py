"""Post agent/automation reports to the #agent-reports Discord channel.

The Discord process (discord_bot.py) creates the channel + a webhook on
startup and drops the webhook URL in AGENT_DATA_DIR/agent_reports_webhook.txt;
any process (main_v2 cron ticks: team tasks, nightly applier, self-improve)
can then post through the webhook without a bot token. Never raises.
"""
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_HOOK_FILE = Path(os.environ.get("AGENT_DATA_DIR", ".")) / "agent_reports_webhook.txt"
_CHUNK = 1900  # Discord hard limit is 2000 chars/message


def _hook_url() -> str:
    try:
        return _HOOK_FILE.read_text().strip()
    except Exception:
        return ""


async def post(text: str, *, ping_owner: bool = False) -> bool:
    """Send text to #agent-reports via the saved webhook.

    Splits long text into <=1900-char messages. ping_owner=True prepends an
    @mention of DISCORD_OWNER_ID (if configured) so the report notifies
    Owner instead of landing silently. Returns False (never raises) when the
    webhook isn't set up yet or the POST fails.
    """
    url = _hook_url()
    text = (text or "").strip()
    if not url or not text:
        return False
    try:
        owner = os.environ.get("DISCORD_OWNER_ID", "").strip()
        if ping_owner and owner:
            text = f"<@{owner}> {text}"
        import aiohttp
        async with aiohttp.ClientSession() as s:
            for i in range(0, len(text), _CHUNK):
                payload = {
                    "content": text[i:i + _CHUNK],
                    "allowed_mentions": {
                        "parse": [],
                        "users": [owner] if (ping_owner and owner) else [],
                    },
                }
                async with s.post(url, json=payload,
                                  timeout=aiohttp.ClientTimeout(total=15)) as r:
                    if r.status >= 400:
                        logger.warning("discord_ping: webhook HTTP %s", r.status)
                        return False
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("discord_ping failed: %s", e)
        return False
