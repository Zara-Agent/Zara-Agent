"""Gate C closer — out-of-band cron pass over the receipts ledger.

Walks ``claims`` that are still open/failed within N days, re-runs the
deterministic ``is_done()`` against REAL state (catches deferred success —
a commit that landed late, a log row that appeared after the run), and:

  * verified  → mark verified (done, never re-litigated)
  * attempts >= MAX_ATTEMPTS → stuck → TG ping to Owner (human-in-the-loop)
  * else      → bump attempt + re-dispatch the sub-agent with the SAME task
                (the original evidence spec is reused, so the re-run is
                judged against the same bar as the first run)

Bounds that kill runaway:
  * MAX_ATTEMPTS (default 2) re-dispatches, hard.
  * One pass per claim per 60s (the last_checked guard in open_claims).
  * 'verified' rows are never re-litigated; 'stuck' rows never re-dispatch.
  * Re-dispatch reuses SubAgentRunner.run — no live gateway needed — and
    the result is recorded back via record_completion, so even the re-run
    is judged by is_done, not self-report.

Kill switch: ``ZARA_RECEIPT_CLOSER=0``.
Re-dispatch kill switch: ``ZARA_RECEIPT_REDISPATCH=0`` (escalate-only).
Ping chat: ``TELEMETRY_CHAT_ID`` (falls back to 123456789).

Registered as a cron Job in cron/jobs.py — same runner as sentinel/watchdog.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)

_FALLBACK_CHAT = 123456789
_WINDOW_DAYS = 7


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "off", "no", "")


# --------------------------------------------------------------------------- #
# Telegram pager — reuses the telemetry bot (zara-watchdog-telegram-row11)
# --------------------------------------------------------------------------- #

_AGENT_ENV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".agent_env")


def _ensure_pager_env() -> None:
    """The cron process should already have these from the service env,
    but be defensive (the watchdog hit the export-prefix footgun)."""
    if os.environ.get("TELEMETRY_BOT_TOKEN"):
        return
    try:
        with open(_AGENT_ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if line.startswith("TELEMETRY_BOT_TOKEN=") or line.startswith("TELEMETRY_CHAT_ID="):
                    k, _, v = line.partition("=")
                    if v and not k.startswith("export "):
                        os.environ.setdefault(k, v)
    except Exception:
        pass


def ping_owner(text: str) -> bool:
    _ensure_pager_env()
    token = os.environ.get("TELEMETRY_BOT_TOKEN", "")
    chat = os.environ.get("TELEMETRY_CHAT_ID", str(_FALLBACK_CHAT))
    if not token:
        logger.warning("receipts_closer: TELEMETRY_BOT_TOKEN unset — ping skipped")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": int(chat), "text": text[:1900]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception as e:
        logger.warning("receipts_closer: ping failed: %r", e)
        return False


# --------------------------------------------------------------------------- #
# Re-dispatch — re-run the sub-agent with the same task, judge by is_done
# --------------------------------------------------------------------------- #

async def _redispatch(row) -> Optional[Any]:
    subagent = row["subagent"]
    task = row["task_text"]
    chat_id = row["chat_id"]
    if not subagent:
        return None
    try:
        from agents.subagent_base import SubAgentRunner
        from core import agent_workspace as _aw
        ctx: dict = {}
        try:
            ctx["workspace"] = str(_aw.workspace_for(subagent))
        except Exception:
            pass
        logger.info("receipts_closer: re-dispatching %s (claim %s, attempt %d)",
                    subagent, row["id"], row["attempts"] + 1)
        return await SubAgentRunner.run(subagent, task, ctx, chat_id)
    except Exception as e:
        logger.warning("receipts_closer: re-dispatch of %s failed: %r", subagent, e)
        return None


# --------------------------------------------------------------------------- #
# The tick
# --------------------------------------------------------------------------- #

_INFLIGHT: set = set()
_BG_TASKS: set = set()  # strong refs: asyncio only weak-refs tasks


async def _redispatch_bg(row) -> None:
    from core import receipts as R
    from agents.subagent_base import SubAgentResult
    try:
        result = await asyncio.wait_for(
            _redispatch(row), float(os.environ.get("ZARA_SUBAGENT_TIMEOUT_S", "1800")))
        if result is not None:
            R.record_completion(row["id"], result)
            if "[busy]" in (getattr(result, "output", "") or "")[:80]:
                return  # lock contention is not a result; don't page Owner with it
            ping_owner(f"[{row['subagent']} re-run after an earlier failure] "
                       f"task: {str(row['task_text'])[:150]}\n\n"
                       f"{(getattr(result, 'output', '') or '')[:1500]}")
    except asyncio.TimeoutError:
        # Sub-agent timed out — record as a failed attempt so the closer's
        # attempt counter progresses toward 'stuck' instead of retrying
        # indefinitely with the same attempt number.
        logger.warning("receipts_closer: background re-dispatch %s timed out", row.get("id"))
        timeout_result = SubAgentResult(
            output="Sub-agent re-dispatch timed out",
            status="error"
        )
        R.record_completion(row["id"], timeout_result)
    except Exception as e:  # noqa: BLE001
        logger.warning("receipts_closer: background re-dispatch %s failed: %r", row.get("id"), e)
    finally:
        try:
            R.touch(row["id"])
        except Exception:
            pass
        _INFLIGHT.discard(row["id"])


async def tick() -> str:
    if not _env_on("ZARA_RECEIPT_CLOSER", True):
        return "closer: disabled (ZARA_RECEIPT_CLOSER=0)"
    from core import receipts as R
    R.init()
    max_att = _env_int("ZARA_RECEIPT_MAX_ATTEMPTS", 2)
    redispatch_on = _env_on("ZARA_RECEIPT_REDISPATCH", True)

    rows = R.open_claims(window_days=_WINDOW_DAYS, max_attempts=max_att)
    if not rows:
        return "closer: nothing open"

    verified = stuck = dispatched = failed = 0
    for row in rows:
        verdict = R.is_done(row)
        if verdict == "verified":
            R.mark(row["id"], "verified", note="verified by closer re-check")
            verified += 1
            continue
        if int(row["attempts"]) >= max_att:
            R.mark(row["id"], "stuck", note=f"exceeded {max_att} attempts")
            _ping_stuck(row, verdict)
            stuck += 1
            continue
        # not done yet, under the cap → bump + (optionally) re-dispatch
        if redispatch_on and row["subagent"]:
            # 2026-11-06: run in the background. Awaiting a full sub-agent run
            # here hit the job's 120s cap (and would block every other cron job).
            if row["id"] in _INFLIGHT:
                continue
            R.bump_attempt(row["id"])
            _INFLIGHT.add(row["id"])
            _t = asyncio.get_running_loop().create_task(_redispatch_bg(dict(row)))
            _BG_TASKS.add(_t)
            _t.add_done_callback(_BG_TASKS.discard)
            dispatched += 1
        else:
            R.bump_attempt(row["id"])
            dispatched += 1

    return (f"closer: {len(rows)} open → {verified} verified, "
            f"{dispatched} re-dispatched, {stuck} stuck, {failed} failed")


def _ping_stuck(row, verdict: str) -> None:
    sub = row["subagent"] or "?"
    task = (row["task_text"] or "")[:140].replace("\n", " ")
    msg = (f"⚠️ Zara closer: {sub} task didn't produce a verifiable result "
           f"after {row['attempts']} attempt(s). verdict={verdict}.\n"
           f"Task: {task}\n"
           f"(claim #{row['id']}, chat {row['chat_id']}) — check it actually got done.")
    try:
        ping_owner(msg)
    except Exception as e:
        logger.warning("receipts_closer: stuck-ping failed: %r", e)