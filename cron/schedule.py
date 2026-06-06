"""
schedule — parse 5-field cron expressions and compute next-fire times.

Format:    minute hour day-of-month month day-of-week
           (0-59) (0-23) (1-31)     (1-12) (0-6, 0=Sunday)

Each field can be:
  *                  — every value
  5                  — exact value
  1,3,5              — list
  0-9                — range
  * / 5              — step (every 5)
  1-30 / 3           — ranged step
  0-20 / 5           — same

Aliases:
  @yearly, @annually    -> 0 0 1 1 *
  @monthly               -> 0 0 1 * *
  @weekly                -> 0 0 * * 0
  @daily, @midnight      -> 0 0 * * *
  @hourly                -> 0 * * * *
  @every Nm, @every Nh   -> */N in minute/hour only

The package is pure (no I/O, no asyncio).  next_fire_after(when, sched)
returns the next datetime >= when+1minute that matches.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Iterator


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class CronError(ValueError):
    """Raised on a malformed schedule expression."""


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------

ALIASES: dict[str, str] = {
    "@yearly":   "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly":  "0 0 1 * *",
    "@weekly":   "0 0 * * 0",
    "@daily":    "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly":   "0 * * * *",
}


_EVERY_RE = re.compile(r"^@every\s+(\d+)\s*([mh])$", re.IGNORECASE)


def _resolve_alias(expr: str) -> str:
    expr = expr.strip()
    low = expr.lower()
    if low in ALIASES:
        return ALIASES[low]
    m = _EVERY_RE.match(expr)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        if unit == "m":
            return f"*/{n} * * * *"
        if unit == "h":
            return f"0 */{n} * * *"
    return expr


# ---------------------------------------------------------------------------
# Field expansion
# ---------------------------------------------------------------------------

_FIELD_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "dom": (1, 31),
    "month": (1, 12),
    "dow": (0, 6),
}


def is_valid_field(name: str, value: int) -> bool:
    lo, hi = _FIELD_BOUNDS[name]
    return lo <= value <= hi


def _expand_token(token: str, lo: int, hi: int) -> list[int]:
    """Expand one comma-separated token in a cron field."""
    token = token.strip()
    if not token:
        raise CronError(f"empty token in field")

    # Step
    if "/" in token:
        base, _, step_str = token.partition("/")
        try:
            step = int(step_str)
        except ValueError:
            raise CronError(f"bad step {step_str!r}")
        if step <= 0:
            raise CronError(f"step must be > 0, got {step}")
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            start_s, _, end_s = base.partition("-")
            try:
                start, end = int(start_s), int(end_s)
            except ValueError:
                raise CronError(f"bad range {base!r}")
        else:
            try:
                start = int(base)
            except ValueError:
                raise CronError(f"bad value {base!r}")
            end = hi
        if not (lo <= start <= hi) or not (lo <= end <= hi):
            raise CronError(f"value out of bounds: {base}")
        if end < start:
            end = hi
        return list(range(start, end + 1, step))

    # Range
    if "-" in token:
        s, _, e = token.partition("-")
        try:
            start, end = int(s), int(e)
        except ValueError:
            raise CronError(f"bad range {token!r}")
        if not (lo <= start <= hi) or not (lo <= end <= hi) or end < start:
            raise CronError(f"bad range {token!r}")
        return list(range(start, end + 1))

    # Wildcard
    if token == "*":
        return list(range(lo, hi + 1))

    # Plain int
    try:
        v = int(token)
    except ValueError:
        raise CronError(f"bad value {token!r}")
    if not (lo <= v <= hi):
        raise CronError(f"value {v} out of bounds [{lo}, {hi}]")
    return [v]


def expand_field(token: str, name: str) -> set[int]:
    """Expand a full cron field (with comma-separated pieces) into a set."""
    lo, hi = _FIELD_BOUNDS[name]
    out: set[int] = set()
    for piece in token.split(","):
        out.update(_expand_token(piece, lo, hi))
    return out


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

class _Schedule:
    """Internal: holds the expanded fields.  Use parse_schedule() to build."""
    __slots__ = ("minutes", "hours", "doms", "months", "dows", "raw")

    def __init__(self, minutes, hours, doms, months, dows, raw):
        self.minutes = minutes
        self.hours = hours
        self.doms = doms
        self.months = months
        self.dows = dows
        self.raw = raw

    def matches(self, dt: datetime) -> bool:
        if dt.minute not in self.minutes:
            return False
        if dt.hour not in self.hours:
            return False
        if dt.month not in self.months:
            return False
        # Vixie cron semantics: dom and dow are OR'd, BUT a `*` is
        # treated as a no-op (only the restricted field is consulted).
        # So "0 12 * * 1" means Monday only, not "every day at 12 if
        # it happens to be Monday or Monday if it happens to be
        # day-of-month-stamped" — the wildcard doesn't count as a
        # match-source, it just means "don't restrict".
        dom_wildcard = self.doms == set(range(1, 32))
        dow_wildcard = self.dows == set(range(0, 7))
        # Python's weekday(): Mon=0..Sun=6.  Cron's dow: Sun=0..Sat=6.
        # Convert: cron_dow = (python_weekday + 1) % 7
        cron_dow = (dt.weekday() + 1) % 7

        if dom_wildcard and dow_wildcard:
            return True  # both wild, only time-of-day matters
        if dom_wildcard:
            return cron_dow in self.dows
        if dow_wildcard:
            return dt.day in self.doms
        # Both restricted — OR (classic)
        return dt.day in self.doms or cron_dow in self.dows


def parse_schedule(expr: str) -> _Schedule:
    """Parse a cron expression (or alias) into a _Schedule object."""
    expr = _resolve_alias(expr)
    parts = expr.split()
    if len(parts) != 5:
        raise CronError(
            f"expected 5 fields (minute hour dom month dow), got {len(parts)}: {expr!r}"
        )
    m, h, dom, mon, dow = parts
    return _Schedule(
        minutes=expand_field(m, "minute"),
        hours=expand_field(h, "hour"),
        doms=expand_field(dom, "dom"),
        months=expand_field(mon, "month"),
        dows=expand_field(dow, "dow"),
        raw=expr,
    )


# ---------------------------------------------------------------------------
# Next-fire computation
# ---------------------------------------------------------------------------

def next_fire_after(when: datetime, sched, *, inclusive: bool = False) -> datetime:
    """Find the next datetime >= when that matches the schedule.

    `inclusive=True` returns `when` itself if it matches (useful for
    one-shot jobs that are slightly past their nominal time).
    The default is exclusive (skip `when` even if it matches) so a job
    that just fired at HH:MM doesn't immediately re-fire.

    Always advances at least 1 minute to avoid infinite loops on bad input.
    Raises CronError if no match is found within 4 years (shouldn't happen
    for a valid cron, but protects against the impossible).
    """
    cur = when.replace(second=0, microsecond=0)
    if not inclusive:
        cur = cur + timedelta(minutes=1)

    end = when + timedelta(days=366 * 4)
    while cur <= end:
        if sched.matches(cur):
            return cur
        cur += timedelta(minutes=1)
    raise CronError(f"no fire time found within 4 years of {when}")


def iter_fires(start: datetime, end: datetime, sched) -> Iterator[datetime]:
    """Yield every fire time in [start, end] inclusive."""
    cur = start.replace(second=0, microsecond=0)
    while True:
        try:
            nxt = next_fire_after(cur, sched, inclusive=True)
        except CronError:
            return
        if nxt > end:
            return
        yield nxt
        cur = nxt + timedelta(minutes=1)
