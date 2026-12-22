"""Persona and group chat helpers.

Picking a girl ("/zoya", "myra aa ja") makes her answer instead of Zara; "/all"
(or "/group", "sab", "everyone") turns on a group chat; "/zara" goes back:
Zara, Zoya, Myra, Sia, Nova and Rhea ALL answer every message. The model
writes one reply with a "Name: ..." line per girl; this module

  - parses that reply into (girl, text) pieces,
  - says which girls are missing so the gateway can ask for just those,
  - tells the transports (Telegram, Discord) whether a chat is in group mode,

so Telegram can send each girl as her own message and Discord can post each
girl from her own bot account.
"""
from __future__ import annotations

import re

GIRLS = ("zara", "zoya", "myra", "sia", "nova", "rhea")

# "Zoya: hi", "**Zoya:** hi", "- Zoya: hi", "👋 Zoya: hi", "Zoya (smiling): hi"
_TAG_RX = re.compile(
    r"^[\s>*_~`•·\-]*(?:[^\w\s]{1,3}\s*)?[*_]{0,2}"
    r"(zara|zoya|myra|sia|nova|rhea)"
    r"[*_]{0,2}\s*(?:\([^)\n]{0,40}\)\s*)?[:：][*_]{0,2}\s*(.*)$",
    re.IGNORECASE)
# The model sometimes opens with a "[TONE: casual]" tag; never send it.
_TONE_RX = re.compile(r"^\s*\[TONE:\s*[^\]]*\]\s*", re.IGNORECASE)


def girl_chat_on(session) -> bool:
    """True when another girl or the whole group is talking, not plain Zara."""
    who = getattr(session, "active_persona", None)
    return who == "all" or (who in GIRLS and who != "zara")


def is_group(session) -> bool:
    """True when this chat is in group chat (all the girls)."""
    return getattr(session, "active_persona", None) == "all"


def solo_girl(session):
    """The one girl he picked ('zoya', ...), else None (Zara or the group)."""
    return session.active_persona if girl_chat_on(session) and not is_group(session) else None


def split_group_reply(text: str) -> list[tuple[str, str]]:
    """Split a group reply into [(girl, text), ...] in the order written.

    Lines without a name tag continue the current girl's message. Text before
    the first tag goes to Zara. Returns [] when no girl is tagged at all, so
    callers can fall back to sending the reply as one message."""
    parts: list[list] = []
    preamble: list[str] = []
    for line in (text or "").splitlines():
        line = _TONE_RX.sub("", line)
        m = _TAG_RX.match(line)
        if m:
            parts.append([m.group(1).lower(), [m.group(2).rstrip()]])
        elif parts:
            parts[-1][1].append(line.rstrip())
        else:
            preamble.append(line.rstrip())
    if not parts:
        return []
    pre = "\n".join(preamble).strip()
    out = [("zara", pre)] if pre else []
    for who, lines in parts:
        body = "\n".join(lines).strip()
        if body:
            out.append((who, body))
    return out


def missing_girls(parts: list[tuple[str, str]]) -> list[str]:
    said = {who for who, _ in parts}
    return [g for g in GIRLS if g not in said]


def join_group_reply(parts: list[tuple[str, str]]) -> str:
    return "\n".join(f"{who.title()}: {body}" for who, body in parts)


# ── per-girl memory (2026-11-09, Owner) ──────────────────────────────────────
# What Owner says to a girl and what she says back go ONLY in her own notes.
# Zara's stay Zara's. A message to the whole group is heard by each girl, but
# each girl only ever stores her own reply next to it.
import time as _time
from pathlib import Path as _Path


def notes_path(girl: str) -> _Path:
    from core.config import DATA_DIR
    d = _Path(DATA_DIR) / "agent_memories"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{girl}_chat.md"


_ACT_RX = re.compile(r"\*[^*\n]{2,80}\*")


def strip_actions(s: str) -> str:
    """Drop *asterisk stage directions* so they are neither stored nor re-learned."""
    return re.sub(r"[ \t]{2,}", " ", _ACT_RX.sub("", s or "")).strip()


def _session_floor() -> float:
    """Latest /reset time saved for any chat (0 if none)."""
    try:
        import json
        from core.config import DATA_DIR
        with open(_Path(DATA_DIR) / "session_modes.json") as fh:
            data = json.load(fh)
        return max((float(v.get("reset_at") or 0.0) for v in data.values()
                    if isinstance(v, dict)), default=0.0)
    except Exception:
        return 0.0


def _session_lines(lines: list, now: float | None = None) -> list:
    """Only the lines of the chat still going on: stop at a /reset or at a
    silence longer than the session gap, like the main chat does."""
    try:
        from core.config import ZARA_SESSION_GAP_HOURS
        gap = float(ZARA_SESSION_GAP_HOURS) * 3600.0
    except Exception:
        gap = 4 * 3600.0
    floor = _session_floor()
    cur = _time.time() if now is None else now
    out = []
    for line in reversed(lines):
        try:
            ts = _time.mktime(_time.strptime(line[:16], "%Y-%m-%d %H:%M"))
        except (ValueError, OverflowError):
            break
        if ts < floor - 60 or (gap and cur - ts > gap):
            break
        out.append(line)
        cur = ts
    return out[::-1]


def notes_load(girl: str, n: int = 25) -> str:
    try:
        lines = notes_path(girl).read_text(encoding="utf-8").splitlines()
        return strip_actions("\n".join(_session_lines(lines)[-n:]))
    except Exception:
        return ""


def notes_add(girl: str, line: str) -> None:
    line = strip_actions(line) or line
    # The Telegram and Discord bots are separate processes writing the same
    # file; lock around read-modify-write so neither drops the other's line.
    try:
        import fcntl
        p = notes_path(girl)
        with open(str(p) + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            old = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
            old.append(line.replace("\n", " ")[:320])
            tmp = p.with_suffix(".tmp")
            tmp.write_text("\n".join(old[-200:]) + "\n", encoding="utf-8")
            tmp.replace(p)
    except Exception:
        pass


def record_turn(user_text: str, replies: list[tuple[str, str]]) -> None:
    ts = _time.strftime("%Y-%m-%d %H:%M")
    for who, body in replies:
        if who in GIRLS:
            notes_add(who, f"{ts} Owner: {(user_text or '')[:140]} | me: {body[:140]}")
