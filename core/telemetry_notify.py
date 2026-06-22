"""core/telemetry_notify.py — route ops/telemetry alerts through a
dedicated Telegram bot instead of Zara's main persona account.

The 🩺 self-healing report (Ollama/PWA/storage auto-heal) is operational
noise — it shouldn't land in Owner's main Zara chat. This sends it via
a separate bot (the Bot API) to a dedicated ops channel.

Credentials come ONLY from the environment (core.config, which reads
~/.agent_env): TELEMETRY_BOT_TOKEN + TELEMETRY_CHAT_ID. Nothing is ever
hard-coded here. If either is missing, the send is a no-op (logged) so a
mis-config degrades gracefully instead of crashing the telemetry loop.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_API = "https://api.telegram.org/bot{token}/sendMessage"


def send_telemetry_alert(text: str) -> bool:
    """POST ``text`` to the telemetry bot's ops channel. Synchronous
    (call via run_in_executor from async code). Returns True on a 200
    from the Bot API, False on any miss (unset creds, network, API
    error). Never raises."""
    try:
        from core.config import TELEMETRY_BOT_TOKEN, TELEMETRY_CHAT_ID
    except Exception:  # noqa: BLE001
        logger.debug("telemetry_notify: config import failed", exc_info=True)
        return False

    if not TELEMETRY_BOT_TOKEN or not TELEMETRY_CHAT_ID:
        logger.warning(
            "telemetry_notify: TELEMETRY_BOT_TOKEN / TELEMETRY_CHAT_ID not "
            "set in ~/.agent_env — telemetry alert skipped"
        )
        return False

    try:
        import requests
        resp = requests.post(
            _API.format(token=TELEMETRY_BOT_TOKEN),
            json={
                "chat_id": TELEMETRY_CHAT_ID,
                "text": text,
                "parse_mode": "Markdown",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            return True
        # Surface the API error reason (but never the token).
        try:
            desc = resp.json().get("description", resp.text[:200])
        except Exception:  # noqa: BLE001
            desc = resp.text[:200]
        logger.warning("telemetry_notify: bot API %s — %s",
                       resp.status_code, desc)
        return False
    except Exception as e:  # noqa: BLE001
        logger.warning("telemetry_notify: send failed: %s", e)
        return False
