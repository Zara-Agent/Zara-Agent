"""health_check — a daily "is anything silently broken?" sweep + a fast
cloud-auth watchdog.

Motivation: memory archiving was dead for an unknown stretch and nothing
told Owner. This checks the invariants that fail quietly and messages Owner
ONLY when something is actually wrong (no news = good news, no spam).

Rides the existing user_reminders 1-minute tick (cron.reminders.tick calls
tick() here). Two independent gates keep the per-minute cost ~nothing and
avoid a cron.db reseed (the SEED GOTCHA):

  * daily sweep (~24h gate): disk margin, memory-backup freshness, recent
    cron failures, and ollama *daemon* reachability.
  * cloud-auth watchdog (~30m gate): a REAL /api/chat inference against the
    orchestrator model, because that is the one thing the daily sweep was
    blind to. On 2026-07-05 the Pi's ollama daemon silently signed out of
    ollama.com; every `-cloud` model 401'd for ~11h (broke the morning
    briefing, all replies) and nothing alerted — because the old ollama
    check hit /api/tags, which lists LOCAL models and returns 200 even when
    cloud auth is dead. The watchdog exercises the actual cloud path and
    alerts on the up->down transition (Telegram + Discord, @mention), with a
    recovery notice and a 6h re-nudge while still down.

Sends through cron.reminders.telethon_client (already injected by main_v2)
and core.discord_ping (the #agent-reports webhook).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_STAMP = Path.home() / ".agent_data" / "health_check_last"
_INTERVAL_S = 24 * 3600
_BACKUP_STALE_DAYS = 3
# These must match /usr/local/bin/zara-memory-sync.sh, which is the LIVE backup
# (systemd timer, daily 03:32). They are deliberately not load_repo() /
# GITHUB_MEMORY_REPO: that points at youruser/zara-memory, which memory_layer/
# archive.py used and nothing has pushed to since ~2026-06-21. Watching it made
# the health check report a 39-day-stale backup while the real one ran nightly.
_BACKUP_REPO = os.environ.get("ZARA_BACKUP_REPO", "Zara-Agent/Zara-Memories")
_BACKUP_BRANCH = os.environ.get("ZARA_BACKUP_BRANCH", "memory-auto-sync")
# The local clone the sync script commits in. Not files/zara_memory — that is
# the runtime DB directory, a different thing with a confusingly similar name.
_BACKUP_REPO_DIR = os.environ.get(
    "ZARA_BACKUP_REPO_DIR", "/opt/zara-data/repos/zara_memory")
# 2026-08-24: 2.0 -> 0.8. Root is a 6.9G SD card, so 2.0GB is 29% of the
# whole disk -- the check reported "low disk" in the perfectly healthy
# state and shared a channel with the cron-failure alerts that matter.
# 0.8 leaves real headroom on a 7G card and sits ABOVE the storage
# guardian's 0.4 auto-clean trigger, so the order is warn-then-clean.
_DISK_MIN_GB = float(os.environ.get("ZARA_DISK_MIN_GB", "0.8"))

# --- cloud-auth watchdog tuning -------------------------------------------
_AUTH_STATE = Path.home() / ".agent_data" / "auth_health.json"
_AUTH_INTERVAL_S = 30 * 60      # how often to actually probe the cloud path
_FAIL_THRESHOLD = 2            # consecutive failed probes before we alarm
_RENUDGE_S = 6 * 3600          # while still down, re-remind at most this often
_PROBE_ATTEMPTS = 3            # within-tick retries (filters transient blips)
_PROBE_BACKOFF_S = 5.0
_PROBE_TIMEOUT_S = 20.0

# under-voltage / brownout watchdog (Pi throttle flags)
_POWER_STATE = Path.home() / ".agent_data" / "power_health.json"
_POWER_INTERVAL_S = 10 * 60     # how often to read the throttle flags
_POWER_RENUDGE_S = 3 * 3600     # while power still bad, renudge at most this often
_VCGENCMD = "/usr/bin/vcgencmd"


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
    """Daemon reachability only. NOTE: /api/tags lists LOCAL models and
    returns 200 even when ollama.com cloud auth is dead — the cloud path is
    validated separately by the auth watchdog (_check_ollama_auth)."""
    try:
        import requests
        from core.config import OLLAMA_URL
        r = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        if r.status_code != 200:
            return f"ollama daemon returned HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"ollama daemon unreachable ({type(e).__name__})"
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
    """Freshness of the nightly memory backup, read from the LOCAL clone.

    Deliberately not the GitHub API. zara-memory-sync.sh pushes over SSH to
    Zara-Agent/Zara-Memories, while load_pat() holds a token for the personal
    `youruser` account — that token gets 404 on the org repo, so an API check
    cannot distinguish "no access" from "never pushed" and will invent an
    alert either way. The local repo needs no credentials and knows both the
    commit date and whether it reached origin.

    Returns None when the repo isn't present (backup not configured here →
    not an alert).
    """
    try:
        import subprocess
        repo_dir = Path(_BACKUP_REPO_DIR)
        if not (repo_dir / ".git").exists():
            return None

        def _git(*args: str) -> str:
            return subprocess.run(
                ("git", "-C", str(repo_dir)) + args,
                capture_output=True, text=True, timeout=20).stdout.strip()

        local = _git("rev-parse", "--verify", _BACKUP_BRANCH)
        if not local:
            return (f"memory backup branch {_BACKUP_BRANCH} missing in "
                    f"{repo_dir} — the daily sync has never run")

        ts = _git("log", "-1", "--format=%ct", _BACKUP_BRANCH)
        if ts.isdigit():
            age_days = (time.time() - int(ts)) / 86400
            if age_days > _BACKUP_STALE_DAYS:
                return (f"memory backup is STALE — last commit "
                        f"{age_days:.0f} days ago")

        # Committed but never pushed is its own failure: the SD card dying
        # would still lose everything. Only report it when we can actually see
        # the remote-tracking ref.
        remote = _git("rev-parse", "--verify", f"origin/{_BACKUP_BRANCH}")
        if remote and remote != local:
            ahead = _git("rev-list", "--count", f"origin/{_BACKUP_BRANCH}..{_BACKUP_BRANCH}")
            if ahead.isdigit() and int(ahead) > 0:
                return (f"memory backup has {ahead} commit(s) not pushed to "
                        f"origin/{_BACKUP_BRANCH}")
    except Exception as e:  # noqa: BLE001
        logger.debug("backup freshness check failed: %s", e)
    return None


def _check_cron_failures() -> str | None:
    try:
        import sqlite3
        # core.config.DATA_DIR, not Path.home(): the runner writes cron.db into
        # AGENT_DATA_DIR (/opt/zara/.agent_data, 24MB and live),
        # while ~/.agent_data/cron.db is a 0-byte leftover. This check read the
        # empty one, so it reported "no cron failures" unconditionally — it
        # stayed silent through the nightly `dreaming` timeouts.
        from core.config import DATA_DIR
        db = Path(DATA_DIR) / "cron.db"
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


# ---------------------------------------------------------------------------
# Cloud-auth watchdog
# ---------------------------------------------------------------------------

def _check_ollama_auth() -> str | None:
    """Exercise the REAL cloud inference path (POST /api/chat with the
    orchestrator model). Returns None on success, else a short reason.

    Retries within the call to absorb transient cloud blips, so a single
    returned reason means every attempt failed. This is deliberately the
    same path every real reply/briefing uses, so it catches the ollama.com
    sign-out that /api/tags cannot see.

    2026-08-31: the orchestrator (openai/gpt-oss-120b) hung on every probe
    for hours while the rest of cloud was fine (kimi 12s, glm 4s,
    gpt-oss:120b-cloud 1s the same hour) and this watcher paged
    "DOWN - re-auth" repeatedly while Owner was actively using ollama. A
    sign-out answers 401 INSTANTLY - never a timeout - so after the
    primary retries exhaust we probe the fallback ladder: if ANY other
    model answers, cloud is UP and we log a degraded-orchestrator note
    instead of alarming. A DOWN page now really means every model failed."""
    import requests
    from core.config import OLLAMA_URL, MODEL, fallback_model_chain

    def _try(model: str) -> tuple[bool, str]:
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 1},
                },
                timeout=_PROBE_TIMEOUT_S,
            )
            if r.status_code == 401:
                return False, "Unauthorized — signed out of ollama.com"
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            try:
                body = r.json()
            except Exception:
                body = {}
            if isinstance(body, dict) and body.get("error"):
                return False, str(body["error"])[:120]
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, type(e).__name__

    last = "unknown error"
    for attempt in range(_PROBE_ATTEMPTS):
        ok, last = _try(MODEL)
        if ok:
            return None  # healthy
        if attempt < _PROBE_ATTEMPTS - 1:
            time.sleep(_PROBE_BACKOFF_S)
    if any(s in last.lower() for s in ("unauthorized", "401", "403",
                                       "signed out")):
        return last
    # One hung model is not a cloud outage (see docstring). Ladder before
    # alarming; stay up if any fallback answers.
    for fb in fallback_model_chain(MODEL)[1:]:
        ok, fb_reason = _try(fb)
        if ok:
            logger.warning(
                "auth watchdog: orchestrator %s degraded (%s) but cloud "
                "reachable via %s — NOT paging DOWN", MODEL, last, fb)
            return None
    return f"{last} (all models failed, not just the orchestrator)"


def _load_auth_state() -> dict:
    try:
        return json.loads(_AUTH_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_auth_state(st: dict) -> None:
    try:
        _AUTH_STATE.parent.mkdir(parents=True, exist_ok=True)
        _AUTH_STATE.write_text(json.dumps(st), encoding="utf-8")
    except Exception:
        logger.debug("auth watchdog: could not persist state")


def _fmt_dur(secs: float) -> str:
    secs = int(max(0, secs))
    h, rem = divmod(secs, 3600)
    m = rem // 60
    return f"{h}h {m}m" if h else f"{m}m"


# The daemon runs with HOME=/opt/zara-data, so its cloud identity lives
# there; fall back to the interactive HOME. Cloud auth on this build is
# device-signin only (OLLAMA_API_KEY is ignored for serving — verified), and
# the signin de-authorizes server-side every day or two, so make recovery a
# single tap: the connect URL is just name + base64(public key), exactly what
# `ollama signin` prints, computed here without spawning the TUI.
_DAEMON_PUBKEY_CANDIDATES = (
    Path("/opt/zara-data/.ollama/id_ed25519.pub"),
    Path.home() / ".ollama" / "id_ed25519.pub",
)


def _signin_url() -> str:
    """Best-effort ollama.com device re-auth URL. '' if the key isn't found."""
    import base64
    import getpass
    for p in _DAEMON_PUBKEY_CANDIDATES:
        try:
            pub = p.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if pub.startswith("ssh-"):
            # ollama emits standard base64 with the padding stripped; match it
            # exactly so the link authorizes.
            key = base64.b64encode(pub.encode()).decode().rstrip("=")
            return f"https://ollama.com/connect?name={getpass.getuser()}&key={key}"
    return ""


async def _notify(text: str, *, ping_owner: bool = False) -> None:
    """Best-effort fan-out to Owner on Telegram AND Discord. Never raises."""
    try:
        from cron import reminders as _rem
        from core.config import ALLOWED_CHAT_IDS
        client = getattr(_rem, "telethon_client", None)
        if client is not None and ALLOWED_CHAT_IDS:
            await client.send_message(ALLOWED_CHAT_IDS[0], text)
    except Exception:
        logger.exception("health alert: telegram send failed")
    try:
        from core import discord_ping
        await discord_ping.post(text, ping_owner=ping_owner)
    except Exception:
        logger.exception("health alert: discord send failed")


async def _auth_watch(now: float) -> str:
    """Fast cloud-auth watchdog with its own 30m gate. Returns a short note
    for the cron log; alerts Owner on the up->down transition (and recovery).
    Never raises into the caller."""
    st = _load_auth_state()
    if now - float(st.get("last_check", 0) or 0) < _AUTH_INTERVAL_S:
        return ""
    st["last_check"] = now

    reason = await asyncio.to_thread(_check_ollama_auth)

    if reason is None:
        note = " auth-ok"
        if st.get("state") == "down":
            down = _fmt_dur(now - float(st.get("down_since", now) or now))
            await _notify(
                f"✅ Zara back online — cloud models reachable again "
                f"(was down ~{down}).",
                ping_owner=False,
            )
            note = " auth-recovered"
        st.update(state="up", fails=0)
        st.pop("down_since", None)
        st.pop("first_fail", None)
        _save_auth_state(st)
        return note

    # a failing probe
    st["fails"] = int(st.get("fails", 0)) + 1
    st.setdefault("first_fail", now)

    if st.get("state") != "down" and st["fails"] >= _FAIL_THRESHOLD:
        st["state"] = "down"
        st["down_since"] = float(st.get("first_fail", now) or now)
        st["last_alert"] = now
        _save_auth_state(st)
        if any(s in (reason or "").lower() for s in
               ("unauthorized", "401", "403", "signed out")):
            link = _signin_url()
            fix = (f"👉 Re-auth (log into ollama.com first, then tap): {link}"
                   if link else "Fix: run `ollama signin` on the Pi.")
        else:
            fix = ("Not an auth failure — every model failed, this is "
                   "cloud/connectivity. Check https://status.ollama.com.")
        await _notify(
            "🚨 Zara is DOWN — cloud models unreachable.\n"
            f"Reason: {reason}\n"
            "Every reply and the morning briefing fail until this is fixed.\n"
            f"{fix}",
            ping_owner=True,
        )
        return " auth-DOWN-alerted"

    if st.get("state") == "down" and (now - float(st.get("last_alert", 0) or 0)) >= _RENUDGE_S:
        st["last_alert"] = now
        _save_auth_state(st)
        down = _fmt_dur(now - float(st.get("down_since", now) or now))
        if any(s in (reason or "").lower() for s in
               ("unauthorized", "401", "403", "signed out")):
            link = _signin_url()
            fix = (f"👉 Re-auth: {link}" if link
                   else "Run `ollama signin` on the Pi to restore.")
        else:
            fix = "Not auth — every model failing is cloud/connectivity."
        await _notify(
            f"🚨 Zara still DOWN (~{down}) — cloud models unreachable.\n"
            f"Reason: {reason}\n{fix}",
            ping_owner=True,
        )
        return " auth-still-down"

    _save_auth_state(st)
    return f" auth-fail({st['fails']})"


def _read_throttled() -> int | None:
    """Raspberry Pi throttling/undervoltage bitmask, or None if unavailable."""
    import subprocess
    try:
        out = subprocess.run([_VCGENCMD, "get_throttled"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().split("=", 1)[1], 16)
    except Exception:
        return None


def _save_power_state(st: dict) -> None:
    try:
        _POWER_STATE.parent.mkdir(parents=True, exist_ok=True)
        _POWER_STATE.write_text(json.dumps(st), encoding="utf-8")
    except Exception:
        logger.debug("power watchdog: could not persist state")


async def _power_watch(now: float) -> str:
    """Watch for under-voltage/brownouts. Bits: 0x1 = UV now, 0x10000 = UV has
    occurred, 0x40000 = throttling has occurred. UV on this box corrupts SSD
    writes and drops WiFi, so alert loudly. Own 10m gate. Never raises."""
    try:
        st = json.loads(_POWER_STATE.read_text(encoding="utf-8"))
    except Exception:
        st = {}
    if now - float(st.get("last_check", 0) or 0) < _POWER_INTERVAL_S:
        return ""
    st["last_check"] = now

    val = await asyncio.to_thread(_read_throttled)
    if val is None:
        return ""  # not a Pi / vcgencmd missing — stay quiet

    live_uv = bool(val & 0x1)
    occurred = val & 0xF0000                 # any "has occurred" bit
    alerted = int(st.get("alerted_occurred", 0))

    # A clean reboot clears the occurred bits — reset memory so the next
    # brownout after a reboot alerts again.
    if occurred == 0 and not live_uv:
        st.update(alerted_occurred=0)
        st.pop("last_alert", None)
        _save_power_state(st)
        return " power-ok"

    new_occurrence = bool(occurred & ~alerted)
    renudge = live_uv and (now - float(st.get("last_alert", 0) or 0)) >= _POWER_RENUDGE_S

    if new_occurrence or renudge:
        st["alerted_occurred"] = alerted | occurred
        st["last_alert"] = now
        _save_power_state(st)
        parts = []
        if live_uv:
            parts.append("under-voltage RIGHT NOW")
        if val & 0x10000:
            parts.append("under-voltage has occurred")
        if val & 0x40000:
            parts.append("throttling has occurred")
        what = "; ".join(parts) or f"throttle flags {hex(val)}"
        await _notify(
            "⚡ Pi POWER WARNING — " + what + ".\n"
            "Under-voltage on this box silently corrupts SSD writes "
            "(zero-length files / git corruption) and drops WiFi.\n"
            "Fix: use the official 27W (5V/5A) USB-C supply, and run the USB "
            "drive off a powered hub (not the Pi). "
            f"(raw: {hex(val)})",
            ping_owner=True,
        )
        return " power-ALERTED"

    _save_power_state(st)
    return " power-warn"


async def tick() -> str:
    """Cron callable (driven by cron.reminders.tick). Runs the fast
    cloud-auth watchdog every tick (own 30m gate), then the daily-gated
    full sweep. Pings Owner only when something is wrong. Never raises."""
    now = time.time()

    auth_note = ""
    try:
        auth_note = await _auth_watch(now)
    except Exception:
        logger.exception("auth watchdog failed")

    power_note = ""
    try:
        power_note = await _power_watch(now)
    except Exception:
        logger.exception("power watchdog failed")

    if not _due(now):
        return ("not due" + auth_note + power_note).strip()
    _mark(now)  # mark BEFORE running so a slow check can't double-fire

    # Run the blocking probes OFF the event-loop thread. A bare requests.get
    # on the loop thread of the long-running bot fails ~instantly (the same
    # false-positive that hit proactive.py's telemetry) AND would block the
    # loop for up to ~20s; asyncio.to_thread avoids both.
    def _run_all() -> list[str]:
        return [p for p in (
            _check_ollama(), _check_disk(),
            _check_backup_freshness(), _check_cron_failures(),
        ) if p]

    problems = await asyncio.to_thread(_run_all)

    if not problems:
        logger.info("health check: all green")
        return ("all green" + auth_note + power_note).strip()

    msg = "🩺 health check found issue(s):\n" + "\n".join(f"• {p}" for p in problems)
    await _notify(msg)
    logger.warning("health check: %s", "; ".join(problems))
    return (f"issues: {len(problems)}" + auth_note + power_note).strip()
