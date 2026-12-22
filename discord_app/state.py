"""Process-wide Discord state shared by the modules in this package."""

from __future__ import annotations

import logging
from core.config import DISCORD_AGENT_MAP


logger = logging.getLogger("discord_bot")

_MAX = 1990  # Discord hard cap is 2000 chars/message

# Live discord.py clients by pet name, the canonical→pet reverse map, and the
# last channel a bot was addressed in (so delegated results land in the right
# place). Populated at startup / per message.
_clients: dict = {}
_CANON2PET = {v: k for k, v in DISCORD_AGENT_MAP.items()}
_state = {"channel_id": None, "last_doc_id": None}
