"""memory_layer/format.py — render a single turn block to markdown.

A turn block looks like:

    ## 14:23:05 — user

    > the actual content, with newlines preserved

    (blank line between blocks for readability)

The format is intentionally trivial — it's a human-readable log, not
a structured format. The sqlite index in store.py is what makes
searching fast; the markdown file is the source of truth.
"""
from __future__ import annotations

from typing import Literal

RoleStr = Literal["user", "assistant"]


def render_turn_block(ts_iso: str, role: str, content: str) -> str:
    """Render a single turn to a markdown block.

    ``ts_iso`` is the timestamp; we render only the HH:MM:SS portion in
    the heading to keep day files scannable. The full ISO string lives
    in the sqlite index for ordering.

    ``role`` must be one of {"user", "assistant"}. The test suite and
    write_gate never pass anything else; if they do we fall back to
    "user" rather than crash (caller logs at INFO).

    ``content`` is blockquoted. Newlines in content are preserved as
    hard breaks inside the blockquote (two trailing spaces on each
    line) so the rendered text matches the original line count.
    """
    role_norm = role if role in ("user", "assistant") else "user"
    # ts_iso examples accepted: "2026-06-04T14:23:05", "14:23:05",
    # "2026-06-04 14:23:05". Take the last time-looking chunk.
    time_part = _extract_time(ts_iso)
    head = f"## {time_part} — {role_norm}"
    body = "\n".join(_blockquote_line(line) for line in content.split("\n"))
    return f"{head}\n\n{body}\n"


def _extract_time(ts_iso: str) -> str:
    """Return the HH:MM:SS portion of an ISO-ish timestamp string."""
    s = (ts_iso or "").strip()
    if not s:
        return "00:00:00"
    # the time portion is whatever follows a 'T' or a space, before any
    # trailing timezone marker.
    if "T" in s:
        s = s.split("T", 1)[1]
    elif " " in s:
        s = s.split(" ", 1)[1]
    # cut at timezone/offset/fractional markers
    for stop in ("+", "-", ".", "Z"):
        if stop in s:
            # careful: we want the *first* stop that appears as a TZ
            # marker. The first `-` after the hours is a sign, that's
            # correct. So just take the leading HH:MM:SS.
            break
    # keep only digits and colons, then truncate to HH:MM:SS
    out = "".join(c for c in s if c.isdigit() or c == ":")
    parts = out.split(":")
    if len(parts) >= 3 and all(p.isdigit() for p in parts[:3]):
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}:{int(parts[2]):02d}"
    return out or "00:00:00"


def _blockquote_line(line: str) -> str:
    """Wrap a single line as a markdown blockquote, preserving hard breaks."""
    if not line:
        return ">"
    # Two trailing spaces = markdown hard line break
    return f"> {line}  "
