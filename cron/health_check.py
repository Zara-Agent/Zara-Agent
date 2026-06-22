"""health_check — a daily "is anything silently broken?" sweep.

Motivation: memory archiving was dead for an unknown stretch and nothing
told Owner. This checks the invariants that fail quietly and messages Owner
ONLY when something is actually wrong (no news = good news, no spam).

Rides the existing user_reminders 1-minute tick (cron.reminders.tick calls
tick() here), with an internal ~24h gate — so it costs ~nothing per minute
and never needs a cron.db reseed (the SEED GOTCHA).

Checks:
  1. ollama reachable (every LLM call depends on :11434)
  2. disk space margin
  3. memory backup freshness — the last commit on the GitHub archive repo
     (the silent-archive case). Skipped cleanly if no token is configured.
  4. recent cron-job failures (last 24h)

Sends through cron.reminders.telethon_client (already injected by main_v2).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_STAMP = Path.home() / ".agent_data" / "health_check_last"
_INTERVAL_S = 24 * 3600
_BACKUP_STALE_DAYS = 3
_DISK_MIN_GB = 2.0


def _due(now: float) -> bool:
    try:
        if _STAMP.exists():
            return (now - _STAMP.stat().st_mtime) >= _INTERVAL_S
    except Exception:
        pass
    return True


def _mark(now: float) -> None:
    try:
        _STAMP.parent.mkdir(parents=True, exist_ok=True)
        _STAMP.write_text(str(now), encoding="utf-8")
    except Exception:
        pass


def _check_ollama() -> str | None:
    try:
        import requests
        from core.config import OLLAMA_URL
        r = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        if r.status_code != 200:
            return f"ollama returned HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"ollama unreachable ({type(e).__name__})"
    return None


def _check_disk() -> str | None:
    try:
        from utils.storage_guardian import get_storage_info
        info = get_storage_info()
        gb = info.get("raw_avail_gb", 100.0)
        if gb < _DISK_MIN_GB:
            return f"low disk: {info.get('avail', f'{gb:.1f}GB')} free"
    except Exception as e:  # noqa: BLE001
        logger.debug("disk check failed: %s", e)
    return None


def _check_backup_freshness() -> str | None:
    """Last commit on the GitHub archive repo. None on success or when no
    token is configured (can't check → don't false-alarm)."""
    try:
        import requests
        from memory_layer.auth import load_pat, load_repo
        try:
            pat = load_pat()
        except Exception:
            return None  # no token → backup not configured; not an alert
        repo = load_repo()
        r = requests.get(
            f"https://api.github.com/repos/{repo}/commits",
            headers={"Authorization": f"token {pat}",
                     "Accept": "application/vnd.github+json"},
            params={"per_page": 1}, timeout=15)
        if r.status_code == 409:  # empty repo — never pushed
            return f"memory backup repo {repo} is EMPTY (no commits ever)"
        if r.status_code != 200:
            return f"can't read backup repo {repo} (HTTP {r.status_code})"
        items = r.json()
        if not items:
            return f"memory backup repo {repo} has no commits"
        date_s = items[0]["commit"]["committer"]["date"]  # ISO8601 Z
        dt = datetime.fromisoformat(date_s.replace("Z", "+00:00"))
        age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400
        if age_days > _BACKUP_STALE_DAYS:
            return f"memory backup is STALE — last commit {age_days:.0f} days ago"
    except Exception as e:  # noqa: BLE001
        logger.debug("backup freshness check failed: %s", e)
    return None


def _check_cron_failures() -> str | None:
    try:
        import sqlite3
        db = Path.home() / ".agent_data" / "cron.db"
        if not db.exists():
            return None
        since = time.time() - 86400
        con = sqlite3.connect(str(db))
        try:
            rows = con.execute(
                "select j.name, count(*) from runs r join jobs j on j.id=r.job_id "
                "where r.status='failed' and r.started_at > ? group by j.name",
                (since,)).fetchall()
        finally:
            con.close()
        if rows:
            parts = ", ".join(f"{n}×{c}" for n, c in rows)
            return f"cron jobs failing (24h): {parts}"
    except Exception as e:  # noqa: BLE001
        logger.debug("cron failure check failed: %s", e)
    return None


async def tick() -> str:
    """Cron callable (driven by cron.reminders.tick). Daily-gated; pings
    Owner only when a check fails. Never raises into the caller."""
    now = time.time()
    if not _due(now):
        return "not due"
    _mark(now)  # mark BEFORE running so a slow check can't double-fire

    # Run the blocking probes OFF the event-loop thread. A bare requests.get
    # on the loop thread of the long-running bot fails ~instantly (the same
    # false-positive that hit proactive.py's telemetry) AND would block the
    # loop for up to ~20s; asyncio.to_thread avoids both.
    import asyncio

    def _run_all() -> list[str]:
        return [p for p in (
            _check_ollama(), _check_disk(),
            _check_backup_freshness(), _check_cron_failures(),
        ) if p]

    problems = await asyncio.to_thread(_run_all)

    if not problems:
        logger.info("health check: all green")
        return "all green"

    msg = "🩺 health check found issue(s):\n" + "\n".join(f"• {p}" for p in problems)
    try:
        from cron import reminders as _rem
        from core.config import ALLOWED_CHAT_IDS
        client = getattr(_rem, "telethon_client", None)
        if client is not None and ALLOWED_CHAT_IDS:
            await client.send_message(ALLOWED_CHAT_IDS[0], msg)
    except Exception:
        logger.exception("health check: failed to send alert")
    logger.warning("health check: %s", "; ".join(problems))
    return f"issues: {len(problems)}"
