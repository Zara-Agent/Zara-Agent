"""utils/edit_throttle.py — pace message edits so Telegram doesn't flood-ban us.

Edit-in-place streaming rewrites one message as tokens arrive. The first
implementation debounced at 250 ms — four edits a second, roughly ten times
what Telegram tolerates on a single message — and swallowed the resulting
FloodWaitError with a bare ``except Exception: pass``. Nothing backed off, so
every further edit extended the penalty. Observed 2026-08-18 04:43-04:46:
required waits of 271s, 210s, 142s, 129s, 98s in three minutes.

The damage was not the slow edits. It was the finaliser: when the last
``edit(reply)`` hit a FloodWait it fell through to delete + resend, which
spends TWO more API calls on an already-penalised chat. Both failed, the
placeholder was already deleted, and the actual answer was never delivered —
``v2 handler failed: A wait of 97 seconds ... SendMessageRequest``. Owner
asked a missing-reply complaint and Zara insisted she had sent it. She had; it
never left.

So this class enforces three rules:

1. **Pace.** At most one edit per ``min_interval`` (default 1.5 s).
2. **Back off.** A FloodWait starts a cooldown; edits during it are dropped,
   not queued. Dropping is correct for streaming — each edit supersedes the
   last, so a skipped intermediate frame costs nothing.
3. **Never trade a delivered message for a lost one.** ``note_flood`` tells
   the caller how long to wait; the finaliser waits and retries the edit
   rather than deleting a message it may not be able to replace.

Pure and clock-injectable so the behaviour is testable without sleeping.
"""
from __future__ import annotations

import re
import time
from typing import Callable, Optional

#: "A wait of 271 seconds is required (caused by EditMessageRequest)"
_WAIT_RX = re.compile(r"wait of (\d+(?:\.\d+)?) seconds", re.IGNORECASE)

DEFAULT_MIN_INTERVAL = 1.5
#: Longest we will block a turn waiting out a flood before giving up on the
#: edit. Beyond this the user is better served by an error than by a hang.
DEFAULT_MAX_SLEEP = 120.0


def flood_seconds(exc: BaseException) -> Optional[float]:
    """Seconds Telegram wants us to wait, or None if this isn't a flood error.

    Duck-typed on ``.seconds`` rather than importing telethon, so this module
    (and its tests) stay dependency-free. Falls back to parsing the message
    because some wrappers re-raise the text without the attribute.
    """
    secs = getattr(exc, "seconds", None)
    if isinstance(secs, (int, float)) and secs >= 0:
        return float(secs)
    if "flood" in type(exc).__name__.lower() or "wait of" in str(exc).lower():
        m = _WAIT_RX.search(str(exc))
        if m:
            return float(m.group(1))
    return None


class EditThrottle:
    """Rate limiter for edits to a single message."""

    def __init__(
        self,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        *,
        max_sleep: float = DEFAULT_MAX_SLEEP,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self.max_sleep = max(0.0, float(max_sleep))
        self._clock = clock
        self._last_edit = float("-inf")
        self._blocked_until = float("-inf")
        self.floods = 0          # how many times we were told to back off
        self.skipped = 0         # edits dropped by pacing or cooldown

    # ── state ─────────────────────────────────────────────────────────────

    def cooldown_remaining(self) -> float:
        """Seconds left on a flood cooldown; 0.0 when clear."""
        return max(0.0, self._blocked_until - self._clock())

    @property
    def cooling(self) -> bool:
        return self.cooldown_remaining() > 0.0

    def ready(self) -> bool:
        """True when an edit may be sent now."""
        if self.cooling:
            return False
        return (self._clock() - self._last_edit) >= self.min_interval

    # ── transitions ───────────────────────────────────────────────────────

    def mark_sent(self) -> None:
        self._last_edit = self._clock()

    def skip(self) -> None:
        self.skipped += 1

    def note_flood(self, seconds: float) -> float:
        """Record a FloodWait. Returns the cooldown actually applied.

        Cooldowns extend, never shorten: a second flood arriving while we are
        already backing off must not let an earlier, longer wait be forgotten.
        """
        secs = max(0.0, float(seconds))
        self.floods += 1
        until = self._clock() + secs
        if until > self._blocked_until:
            self._blocked_until = until
        # Pacing restarts too, so we don't fire the instant the cooldown ends.
        self._last_edit = self._blocked_until
        return self.cooldown_remaining()

    def sleep_for_final(self) -> float:
        """How long the finaliser should wait before retrying its edit.

        0.0 when clear. Capped at ``max_sleep`` — past that we would be
        holding the turn open longer than the answer is worth.
        """
        return min(self.cooldown_remaining(), self.max_sleep)

    def handle(self, exc: BaseException) -> Optional[float]:
        """Convenience: if ``exc`` is a flood error, start the cooldown and
        return its length; otherwise return None so the caller can treat it
        as an ordinary failure."""
        secs = flood_seconds(exc)
        if secs is None:
            return None
        return self.note_flood(secs)

    def stats(self) -> dict:
        return {"floods": self.floods, "skipped": self.skipped,
                "cooldown_s": round(self.cooldown_remaining(), 1)}
