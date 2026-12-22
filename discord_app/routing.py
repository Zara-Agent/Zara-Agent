"""Who may talk to which bot, mode commands and channel context."""

from __future__ import annotations

from core.config import DATA_DIR, DISCORD_CHANNEL_OWNERS, DISCORD_OWNER_ID
from pathlib import Path
from core.system_prompt import VALID_MODES as _VALID_MODES
from discord_app.state import logger


def _allowed(message) -> bool:
    if message.author.bot:
        return False  # never react to bots (incl. ourselves) — prevents loops
    if not DISCORD_OWNER_ID or str(message.author.id) != str(DISCORD_OWNER_ID):
        return False  # fail closed: no owner configured -> answer nobody
    return True


def _channel_owner(channel_name: str):
    """Which agent identity owns a channel (responds without @mention).
    Returns 'zara'/'coder'/… or None. Matches exact then by prefix."""
    ch = (channel_name or "").lower().lstrip("#")
    if ch in DISCORD_CHANNEL_OWNERS:
        return DISCORD_CHANNEL_OWNERS[ch]
    for key, ident in DISCORD_CHANNEL_OWNERS.items():
        if ch.startswith(key + "-") or ch.startswith(key + "_"):
            return ident
    return None


def _set_mode(new_mode: str) -> bool:
    """Write the shared mode file (~/.agent_data/zara_mode.json) that
    core.system_prompt.get_zara_mode reads — so a mode change here also
    applies on Telegram + the PWA (one brain, one persona)."""
    import json
    try:
        (Path(DATA_DIR) / "zara_mode.json").write_text(
            json.dumps({"mode": new_mode}), encoding="utf-8")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("set mode failed: %s", e)
        return False


# Natural-language aliases → canonical modes (so "/mode normal" works).
_MODE_ALIASES = {"normal": "casual", "warm": "casual", "chill": "casual",
                 "professional": "friday", "formal": "friday", "work": "friday"}


def _resolve_mode(word: str):
    """Map a user word to a real mode (via alias or direct), else None."""
    w = (word or "").lower()
    w = _MODE_ALIASES.get(w, w)
    return w if w in _VALID_MODES else None


def _mode_command(text: str):
    """Return the target mode if ``text`` is a /mode command, '' if it's a
    bare/invalid mode command (show help), or None if not a mode command."""
    toks = text.strip().split()
    if not toks:
        return None
    first = toks[0].lower()
    is_cmd = first in ("/mode", "!mode") or (
        first == "mode" and len(toks) == 2 and _resolve_mode(toks[1]) is not None)
    if not is_cmd:
        return None
    if len(toks) >= 2:
        m = _resolve_mode(toks[1])
        if m is not None:
            return m
    return ""  # command but no/invalid mode → show options


def _strip_mention(message, client) -> str:
    txt = message.content or ""
    for m in (f"<@{client.user.id}>", f"<@!{client.user.id}>"):
        txt = txt.replace(m, "")
    return txt.strip()


# Per-channel purpose hints so the bot leans into what the channel is for.
_CHANNEL_HINTS = {
    "email": "the email channel — the user likely wants inbox triage (check_email) or to draft a reply (draft_email).",
    "german": "the German channel — focus on German practice and tutoring.",
    "deutsch": "the German channel — focus on German practice and tutoring.",
    "reminders": "the reminders channel — the user likely wants to set, list, or cancel reminders.",
    "portfolio": "the portfolio channel — the user likely wants portfolio_analytics.",
    "projects": "the projects channel — project tracking, planning, and ideas.",
    "docs": "the documents channel — answer from the indexed documents.",
    "coding": "the coding channel — software/coding work.",
    "research": "the research channel — deep web research.",
    "strategy": "the strategy channel — decisions, planning, trade-offs.",
    "hiring": "the hiring channel — resume screening.",
    "ai-ml-news": "the AI/ML news channel.",
    "vision": "the vision channel — image description/analysis.",
    "voice": "the voice channel — voice notes & transcription.",
}


def _channel_context(ch_name: str) -> str:
    """A short note telling the bot which channel it's replying in (+ what
    that channel is for), injected into the prompt/task."""
    ch = (ch_name or "").lower()
    if not ch:
        return "(You're in a direct message with Owner.)"
    hint = ""
    for key, h in _CHANNEL_HINTS.items():
        if ch == key or ch.startswith(key + "-") or ch.startswith(key + "_"):
            hint = " This is " + h
            break
    return f"(You're replying in the Discord channel #{ch_name}.{hint})"
