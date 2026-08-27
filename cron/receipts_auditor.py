"""Gate D — the auditor. Out-of-band cron pass that re-verifies OLD
verified delegated-work claims against real state, and pings Owner if one
REGRESSED.

The closer (Gate C) never re-litigates a ``verified`` row — by design, once
work is done it's done. But a verified artifact can later disappear: a
commit gets force-pushed away / reverted, a delivered file gets deleted, a
state expires. Zara still remembers it as done. The auditor catches that
temporal failure — "checks even older histories" in the original ask.

It re-runs the SAME deterministic ``is_done()`` the closer used, against
real state. No model in the loop. To avoid transient false alarms (a
network blip on ``git ls-remote``), a regression must persist across
``ZARA_RECEIPT_AUDITOR_GRACE`` consecutive passes (default 2) before it
pings. A claim that comes back verified clears the streak.

Kill switch: ``ZARA_RECEIPT_AUDITOR=0``. Registered @every 30m — it audits
older history, not the hot path, and recheck_every_hours bounds per-pass
work. Pings via the same telemetry bot as the closer
(``TELEMETRY_BOT_TOKEN`` / ``TELEMETRY_CHAT_ID``).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# Reuse the closer's proven telemetry-bot pager (zara-watchdog-telegram-row11).
from cron.receipts_closer import ping_owner  # noqa: E402,F401


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "off", "no", "")


async def tick() -> str:
    if not _env_on("ZARA_RECEIPT_AUDITOR", True):
        return "auditor: disabled (ZARA_RECEIPT_AUDITOR=0)"
    from core import receipts as R
    R.init()
    grace = _env_int("ZARA_RECEIPT_AUDITOR_GRACE", 2)
    rows = R.verified_claims(min_age_hours=24, recheck_every_hours=6, max_rows=40)
    if not rows:
        return "auditor: nothing to re-check"

    rechecked = regressed = recovered = 0
    for row in rows:
        verdict = R.is_done(row)
        rechecked += 1
        if verdict == "verified":
            if int(row["audit_novers"] or 0) > 0:
                R.reset_audit(row["id"])
                recovered += 1
            else:
                R.touch_audit(row["id"])
            continue
        # not verified → potential regression. Bump the streak; ping only
        # once it persists past the grace (transient network blips don't).
        new_n = R.bump_audit(row["id"])
        if new_n >= grace:
            R.mark(row["id"], "regressed", note=f"was verified, now {verdict}")
            _ping_regression(row, verdict)
            regressed += 1
    return (f"auditor: {rechecked} re-checked → {regressed} regressed, "
            f"{recovered} recovered")


def _ping_regression(row, verdict: str) -> None:
    sub = row["subagent"] or "?"
    task = (row["task_text"] or "")[:140].replace("\n", " ")
    msg = (f"⚠️ Zara auditor: a {sub} task that was VERIFIED done has "
           f"regressed (real state now: {verdict}).\n"
           f"Task: {task}\n"
           f"(claim #{row['id']}, chat {row['chat_id']}) — the work may "
           f"have been undone (reverted/deleted). Worth a look.")
    try:
        ping_owner(msg)
    except Exception as e:
        logger.warning("auditor: regression ping failed: %r", e)