"""
cron.jobs — the 6 default scheduled jobs that drive Zara's background
loops, and their tick functions.

Each tick function is a thin coroutine wrapper that calls into the
singleton instance of the corresponding proactive class.  The cron
Runner resolves "cron.jobs:tick_proactive_messenger" via importlib and
awaits the result.  This is the seam between the new scheduler and
the existing proactive classes (which were refactored in Stage 4a to
expose `.tick()` methods).

Singleton instances are created lazily by `bootstrap()`.  Bootstrap is
called once at startup (from main_v2 → gateway.start_cron → here).

Schedules chosen to match the original polling behavior as closely as
possible:

  - proactive_messenger:  every 1m  (the class checks quiet hours
                                          and per-chat "next ping" time)
  - sensory_autonomy:     every 15m (was 15-45m random; we accept a
                                          fixed 15m for reliability)
  - nightly_job_applier: every 30m  (the class only acts in 00-04h)
  - dreaming:             every 5m  (the class only acts after sleep
                                          trigger + 15m quiet)
  - routine_scheduler:   every 1m   (was 15s poll; 1m is fine for
                                          user-defined schedules)
  - german_tutor:         @daily at GERMAN_TIP_HOUR
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

from .job import Job, RetryPolicy, QuietHours
from .memory_jobs import memory_idle_job

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Singletons (set by bootstrap())
# ---------------------------------------------------------------------------

_proactive_messenger = None
_sensory_autonomy = None
_nightly_applier = None
_dreaming = None
_routine_scheduler = None
_german_tutor = None
_bootstrap_done = False

# The live Gateway — set by main_v2 after construction so the
# skill_health job can inspect the registry and delegate fixes to the
# coder sub-agent.  Same wiring pattern as cron.reminders.telethon_client.
_gateway = None


def bootstrap(memory) -> None:
    """Create the singleton instances of the 5 proactive classes and
    the German tutor.  Idempotent — safe to call twice.

    `memory` is the ConversationMemory instance shared with main_v2.
    The GermanTutor doesn't need memory; the other 4 do.
    """
    global _proactive_messenger, _sensory_autonomy, _nightly_applier
    global _dreaming, _routine_scheduler, _german_tutor, _bootstrap_done

    if _bootstrap_done:
        return

    # Imported lazily so this module can be imported without side
    # effects (e.g. by tests).
    from proactive import (
        ProactiveMessenger, SensoryAutonomyLoop, NightlyJobApplier,
        DreamingLoop, RoutineSchedulerLoop,
    )
    from agents.german_tutor import GermanTutor

    _proactive_messenger = ProactiveMessenger(memory)
    _sensory_autonomy = SensoryAutonomyLoop(memory)
    _nightly_applier = NightlyJobApplier()
    _dreaming = DreamingLoop(memory)
    _routine_scheduler = RoutineSchedulerLoop(memory)
    _german_tutor = GermanTutor()
    _bootstrap_done = True
    logger.info("cron.jobs: bootstrapped 6 background-loop singletons")


# ---------------------------------------------------------------------------
# Tick functions (the cron Runner calls these once per fire)
# ---------------------------------------------------------------------------

async def tick_proactive_messenger() -> str:
    """Fire a proactive ping if any chat is due, then the once-a-day
    morning briefing (cron.morning) if it's past briefing time."""
    if _proactive_messenger is None:
        return "skipped (not bootstrapped)"
    await _proactive_messenger.tick()
    note = ""
    try:
        from .morning import maybe_send
        note = await maybe_send(_proactive_messenger.memory)
    except Exception:
        logger.exception("morning briefing hook failed")
    return f"ok{note}"


async def tick_sensory_autonomy() -> str:
    """Run a single telemetry check + (if waking hours) LLM self-assign."""
    if _sensory_autonomy is None:
        return "skipped (not bootstrapped)"
    await _sensory_autonomy.tick()
    return "ok"


async def tick_nightly_job_applier() -> str:
    """Run the nightly job search if we're in the 00-04h window."""
    if _nightly_applier is None:
        return "skipped (not bootstrapped)"
    await _nightly_applier.tick()
    return "ok"



_CONSOLIDATION_GAP_S = 20 * 3600  # once a night, tolerant of 23:00-08:00 fires

# 2026-10-03: per-stage budget for the night's self-improvement pass. It
# awaits a full coder sub-agent run, which is unbounded by design; the
# `dreaming` job's own timeout (600s) was killing the whole chain because of
# it. 300s leaves headroom for the job to finish and report instead of being
# killed mid-stage with an opaque "timeout after 600.0s".
_SELFIMPROVE_BUDGET_S = 300.0


async def _maybe_nightly_consolidation() -> str:
    """Once per night (first dreaming tick >=20h after the last run),
    distill recent day logs into bootstrap facts via
    memory_layer.consolidation. Independent of the /sleep trigger --
    this is the deterministic nightly reflection. Never raises."""
    if _dreaming is None:
        return ""
    try:
        import time as _time
        mem = _dreaming.memory
        now = _time.time()
        try:
            last = float(mem._meta_get(0, "last_consolidation_ts", "0") or 0)
        except (TypeError, ValueError):
            last = 0.0
        if now - last < _CONSOLIDATION_GAP_S:
            return ""
        # mark first so a hung/failed run doesn't re-fire every 5m all night
        mem._meta_set(0, "last_consolidation_ts", str(now))
        from memory_layer.store import Store
        from memory_layer.bootstrap import BootstrapStore
        from memory_layer.consolidation import consolidate
        from core.config import OLLAMA_URL
        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(None, lambda: consolidate(
            Store(), BootstrapStore(),
            ollama_url=OLLAMA_URL, days_back=2, timeout_seconds=90.0,
            memory=mem))  # Row 4 C: facts decay sweep
        logger.info(f"nightly consolidation: {res}")
        if res.get("error"):
            return " consolidation-error"
        return (f" consolidated({res.get('facts_extracted', 0)} facts, "
                f"{res.get('updates_applied', 0)} applied)")
    except Exception as e:
        logger.exception(f"nightly consolidation failed: {e}")
        return " consolidation-error"



async def _maybe_nightly_jobrank() -> str:
    """Once per night, LLM-rerank the job shortlist for fresher-fit
    (core.job_pipeline.llm_rerank) so the morning briefing shows real
    matches, not tag-stuffed listings. Never raises."""
    if _dreaming is None:
        return ""
    try:
        import time as _time
        mem = _dreaming.memory
        now = _time.time()
        try:
            last = float(mem._meta_get(0, "last_jobrank_ts", "0") or 0)
        except (TypeError, ValueError):
            last = 0.0
        if now - last < _CONSOLIDATION_GAP_S:
            return ""
        mem._meta_set(0, "last_jobrank_ts", str(now))
        from core.job_pipeline import llm_rerank
        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(None, llm_rerank)
        logger.info(f"nightly job rerank: {res}")
        n = res.get("ranked", 0)
        return f" jobrank({n})" if n else ""
    except Exception as e:
        logger.exception(f"nightly job rerank failed: {e}")
        return " jobrank-error"



async def _maybe_nightly_selfimprove() -> str:
    """Once per night: Zara reviews her own logs/TODOs and dispatches her
    coder on the worst one (core.self_improve). Never raises."""
    if _dreaming is None or _gateway is None:
        return ""
    try:
        import time as _time
        mem = _dreaming.memory
        now = _time.time()
        try:
            last = float(mem._meta_get(0, "last_selfimprove_ts", "0") or 0)
        except (TypeError, ValueError):
            last = 0.0
        if now - last < _CONSOLIDATION_GAP_S:
            return ""
        mem._meta_set(0, "last_selfimprove_ts", str(now))
        from core.self_improve import run_nightly
        # 2026-10-03: BOUND this stage. run_nightly() awaits a full 'coder'
        # sub-agent run (SubAgentRunner.run -> tool loops), which is why the
        # whole `dreaming` job kept dying on "timeout after 600.0s": this is
        # the last and greediest of the three nightlies chained by
        # tick_dreaming(). Bounding it here means consolidation and jobrank
        # (which ran earlier) are never killed by a runaway coder, and the
        # remaining headroom keeps the job inside its own timeout.
        import asyncio as _aio
        _budget = _SELFIMPROVE_BUDGET_S
        try:
            note = await _aio.wait_for(run_nightly(_gateway), timeout=_budget)
        except _aio.TimeoutError:
            logger.warning(
                "self_improve: exceeded %ss budget — abandoning tonight's "
                "pass (its own last_selfimprove_ts gate stops it re-firing)",
                _budget)
            return " selfimprove(timeout)"
        return f" selfimprove({note})"
    except Exception as e:
        logger.exception(f"nightly self-improve failed: {e}")
        return " selfimprove-error"


async def tick_dreaming() -> str:
    """Check if dreaming should fire (post-sleep + 15m quiet), then run
    the once-a-night bootstrap consolidation (not /sleep-gated)."""
    if _dreaming is None:
        return "skipped (not bootstrapped)"
    await _dreaming.tick()
    note = await _maybe_nightly_consolidation()
    note += await _maybe_nightly_jobrank()
    note += await _maybe_nightly_selfimprove()
    return f"ok{note}"


async def tick_session_summaries() -> str:
    """Write notes on chat sessions that have gone quiet."""
    if _gateway is None:
        return "skipped (no gateway)"
    loop = asyncio.get_event_loop()
    n = await loop.run_in_executor(None, _gateway.summarise_closed_sessions)
    return f"ok ({n} summarised)" if n else "ok"


async def tick_routine_scheduler() -> str:
    """Poll user-defined schedules and fire any that are due."""
    if _routine_scheduler is None:
        return "skipped (not bootstrapped)"
    await _routine_scheduler.tick()
    return "ok"


async def tick_german_tutor() -> str:
    """Send the daily German tip if not already sent today."""
    if _german_tutor is None:
        return "skipped (not bootstrapped)"
    await _german_tutor.tick()
    return "ok"


async def tick_skill_health() -> str:
    """Daily skill-health pass (the OpenSpace loop, native).

    1. Find skills with a high error rate over the last 7 days.
    2. EVOLVED skills (category == "evolved") get auto-delegated to the
       coder sub-agent for a FIX — capped at 2 per run so a bad day
       can't spawn a fix-storm.  The existing validate_evolved_code
       screen + rollback machinery are the safety net.
    3. Broken BUILTINS are never auto-edited — Owner gets a Telegram
       summary instead (builtins are operator territory).
    """
    from gateway.skill_health import get_health

    health = get_health()
    bad = health.unhealthy()
    if not bad:
        n = len(health.stats())
        return f"all healthy ({n} skills tracked)"

    fixed: list[str] = []
    flagged: list[str] = []
    for name, s in bad:
        skill = _gateway.registry.get(name) if _gateway else None
        is_evolved = bool(skill is not None
                          and getattr(skill, "category", "") == "evolved")
        if is_evolved and len(fixed) < 2 and _gateway is not None:
            try:
                from agents.subagent_base import _AGENT_REGISTRY
                coder = _AGENT_REGISTRY.get("coder")
                if coder is not None:
                    errs = "\n".join(f"- {e}" for e in s["last_errors"])
                    task = (
                        f"The evolved skill '{name}' (source: "
                        f"{getattr(skill, 'source', '?')}) is failing "
                        f"{s['error_rate']:.0%} of its {s['calls']} calls "
                        f"this week. Recent errors:\n{errs}\n\n"
                        "Read its source, find the bug, fix it, and "
                        "sanity-check the fix (syntax/import at minimum). "
                        "Do not change its name or schema."
                    )
                    await coder.run_task(task, context={"gateway": _gateway})
                    fixed.append(name)
                    continue
            except Exception:
                logger.exception(f"skill_health: auto-fix of {name} failed")
        flagged.append(f"{name} ({s['error_rate']:.0%} of {s['calls']})")

    # tell Owner what happened (reuse the reminders telethon wiring)
    if fixed or flagged:
        try:
            from cron import reminders as _rem
            from core.config import ALLOWED_CHAT_IDS
            client = getattr(_rem, "telethon_client", None)
            if client is not None and ALLOWED_CHAT_IDS:
                parts = ["🩺 skill health check:"]
                if fixed:
                    parts.append("auto-fix sent to coder: " + ", ".join(fixed))
                if flagged:
                    parts.append("needs your eyes: " + ", ".join(flagged))
                await client.send_message(ALLOWED_CHAT_IDS[0], "\n".join(parts))
        except Exception:
            logger.exception("skill_health: notify failed")

    return f"unhealthy={len(bad)} auto_fixed={len(fixed)} flagged={len(flagged)}"


async def tick_team_tasks() -> str:
    """Drain the team task inbox: run the next queued task (one at a
    time) through the right sub-agent and deliver the report back to
    the chat that queued it."""
    if _gateway is None:
        return "skipped (not bootstrapped)"
    from core import team_tasks
    return await team_tasks.tick(_gateway)


async def tick_portfolio_digest() -> str:
    """Weekly portfolio digest to Owner: a text summary of visits /
    locations / inquiries PLUS the views-by-location bar chart.

    Previously this only sent text, and only to the telemetry ops bot —
    which no-ops when TELEMETRY_* creds are unset, so the digest never
    reached Owner at all (and the graph was never rendered). Now it
    delivers text + PNG to Owner's main chat via the reminders Telethon
    client, falling back to the ops bot only if that client is missing.
    """
    try:
        from core import portfolio
        loop = asyncio.get_event_loop()
        store = portfolio.get_store()
        report = "🗓️ Weekly portfolio digest\n\n" + portfolio.report_text(store)
        # PIL render is blocking → off the loop thread. None if no data/PIL.
        graph_path = await loop.run_in_executor(
            None, portfolio.render_graph, store)

        # Primary: Owner's main chat (same wiring skill_health uses).
        from cron import reminders as _rem
        from core.config import ALLOWED_CHAT_IDS
        client = getattr(_rem, "telethon_client", None)
        if client is not None and ALLOWED_CHAT_IDS:
            chat = ALLOWED_CHAT_IDS[0]
            if graph_path:
                # caption cap is ~1024; send long reports as their own message.
                if len(report) <= 1000:
                    try:
                        await client.send_file(chat, graph_path, caption=report)
                    except Exception as e:
                        logger.exception("portfolio digest: failed to send file")
                        return f"error: failed to send file: {e}"
                else:
                    try:
                        await client.send_message(chat, report)
                    except Exception as e:
                        logger.exception("portfolio digest: failed to send message")
                        return f"error: failed to send message: {e}"
                    try:
                        await client.send_file(chat, graph_path)
                    except Exception as e:
                        logger.exception("portfolio digest: failed to send file")
                        return f"error: failed to send file: {e}"
                return "sent (text+graph)"
            else:
                try:
                    await client.send_message(chat, report)
                except Exception as e:
                    logger.exception("portfolio digest: failed to send message")
                    return f"error: failed to send message: {e}"
                return "sent (text, no graph data)"

        # Fallback: ops bot (text only — the Bot API path can't reach the
        # user-account chat and we have no client here).
        from core.telemetry_notify import send_telemetry_alert
        ok = await loop.run_in_executor(None, send_telemetry_alert, report)
        return "sent via ops bot" if ok else "skipped (no main client, ops bot creds unset)"
    except Exception as e:  # noqa: BLE001
        logger.exception("portfolio digest failed")
        return f"error: {e}"


async def tick_autonomy() -> str:
    """Self-directed agency tick: Zara reflects and may act on her own.

    Gated OFF unless ZARA_AUTONOMY=1, bounded by a cooldown + quiet hours
    inside core.autonomy. Drives the v2 gateway loop (sandboxed tools),
    so this is the safe successor to the legacy shell=True self-assign.
    """
    from core.autonomy import run_autonomy_tick
    return await run_autonomy_tick(_gateway)


async def tick_sentinel_reconcile() -> str:
    """zara-sentinel reconcile sweep — hash the watched roots, diff vs the
    hash db, and append real changes to the change ledger so the gateway
    relays them at Owner's next turn. Pi-side stand-in for the n8n Local
    File Trigger workflow (which adds real-time detection + push paging).

    First run seeds the hashdb silently (records current hashes, appends
    nothing) so the ledger isn't flooded with one 'created' event per
    existing file. Kill switch: ZARA_SENTINEL=0. Returns a short status
    note for the cron log ('' = no-op)."""
    if os.environ.get("ZARA_SENTINEL", "1") == "0":
        return ""
    try:
        import tools.sentinel_event as se
        db = os.environ.get("ZARA_SENTINEL_HASHDB", se.DEFAULT_HASHDB)
        ledger = os.environ.get("ZARA_SENTINEL_LEDGER", se.DEFAULT_LEDGER)
        first_run = not os.path.exists(db) or os.path.getsize(db) == 0
        loop = asyncio.get_running_loop()
        events = await loop.run_in_executor(None, se._reconcile, db)
        if first_run:
            logger.info("sentinel reconcile: seeded hashdb (%d files) "
                        "— no events on first run", len(events))
            return " sentinel-seeded"
        if not events:
            return ""
        for e in events:
            se.append_ledger(e, ledger)
        paged = se.page_events(events)
        logger.info("sentinel reconcile: %d change(s) appended, %d paged",
                    len(events), paged)
        return f" sentinel:{len(events)}changes"
    except Exception as e:  # noqa: BLE001
        logger.warning("sentinel reconcile failed: %s", e)
        return " sentinel-error"


# ---------------------------------------------------------------------------
# Default job factory
# ---------------------------------------------------------------------------

def default_jobs() -> list[Job]:
    """Build the 9 default Job instances (6 proactive + memory_idle +
    user_reminders + skill_health).  Call this to seed the cron
    registry on first start.  Schedules match the original loop
    behaviors (see module docstring)."""
    # We import GERMAN_TIP_HOUR lazily to avoid a hard import path;
    # it's the only one that varies per-deployment.
    from core.config import GERMAN_TIP_HOUR
    daily_at_tip = f"0 {int(GERMAN_TIP_HOUR)} * * *"
    return [
        Job(
            name="proactive_messenger",
            schedule="@every 1m",
            callable="cron.jobs:tick_proactive_messenger",
            description="Send proactive pings to allowed chats on stochastic schedule",
            timeout_seconds=180.0,
            retry=RetryPolicy(max_attempts=2, backoff_seconds=30.0),
            quiet=QuietHours(start_hour=23, end_hour=8),
            tags=["proactive", "user-facing", "telegram"],
        ),
        Job(
            name="sentinel_reconcile",
            schedule="@every 3m",
            callable="cron.jobs:tick_sentinel_reconcile",
            description="zara-sentinel: scan watched roots for changed files and append to the change ledger (Pi-side stand-in for the n8n real-time trigger)",
            timeout_seconds=60.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["sentinel", "background"],
        ),
        Job(
            name="sensory_autonomy",
            schedule="@every 15m",
            callable="cron.jobs:tick_sensory_autonomy",
            description="Telemetry + self-healing + LLM self-assigned task evaluation",
            timeout_seconds=300.0,
            retry=RetryPolicy(max_attempts=1),
            quiet=QuietHours(start_hour=23, end_hour=8),
            tags=["telemetry", "self-healing", "background"],
        ),
        Job(
            name="nightly_job_applier",
            schedule="@every 30m",
            callable="cron.jobs:tick_nightly_job_applier",
            description="Nightly job search + application prep (00-04h; never auto-submits)",
            timeout_seconds=600.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["jobs", "nightly", "user-facing"],
        ),
        Job(
            name="dreaming",
            schedule="@every 5m",
            callable="cron.jobs:tick_dreaming",
            description="Cognitive reflection / memory consolidation (post-sleep only)",
            timeout_seconds=600.0,  # 2026-07-24: was 300, was timing out nightly (13x)
            retry=RetryPolicy(max_attempts=1),
            quiet=QuietHours(start_hour=8, end_hour=23),  # only fires at night
            tags=["memory", "dreaming", "background"],
        ),
        Job(
            name="session_summaries",
            schedule="@every 5m",
            callable="cron.jobs:tick_session_summaries",
            description="Notes on chat sessions that have gone quiet (memory_layer/sessions.py)",
            timeout_seconds=300.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["memory", "background"],
        ),
        Job(
            name="team_tasks",
            schedule="@every 1m",
            callable="cron.jobs:tick_team_tasks",
            description="Team task inbox: run the next queued task through a sub-agent, deliver the report.",
            timeout_seconds=900.0,
        ),
        Job(
            name="routine_scheduler",
            schedule="@every 1m",
            callable="cron.jobs:tick_routine_scheduler",
            description="Fire user-defined /schedule routines that are due",
            timeout_seconds=60.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["user-routines", "background"],
        ),
        Job(
            name="german_tutor",
            schedule=daily_at_tip,
            callable="cron.jobs:tick_german_tutor",
            description="Daily German language tip (idempotent: skips if already sent today)",
            timeout_seconds=120.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["user-facing", "education", "telegram"],
        ),
        Job(
            name="user_reminders",
            schedule="@every 1m",
            callable="cron.reminders:tick",
            description="Fire any user-defined reminders (schedule_reminder skill) that are due",
            # 2026-08-25: 60 -> 180. This job also chains scheduled_agents.tick()
            # and health_check.tick(), whose cloud-auth probe alone measures
            # 8.3s -- and the runner fires every due job in ONE gather barrier,
            # so it competes each minute with team_tasks(900s),
            # proactive_messenger(180s) and routine_scheduler(60s). The tick
            # measures 0.00s standalone; it was never slow, it was starved.
            timeout_seconds=180.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["user-facing", "reminder", "telegram"],
        ),
        Job(
            name="skill_health",
            schedule="0 10 * * *",  # daily 10:00 — after quiet hours
            callable="cron.jobs:tick_skill_health",
            description="Daily skill-health scan: auto-fix failing evolved skills via the coder, flag broken builtins to Owner",
            timeout_seconds=600.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["self-healing", "skills", "background"],
        ),
        Job(
            name="portfolio_digest",
            schedule="0 9 * * 1",  # Mondays 09:00
            callable="cron.jobs:tick_portfolio_digest",
            description="Weekly silent portfolio analytics digest to the ops bot",
            timeout_seconds=120.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["portfolio", "analytics", "digest", "background"],
        ),
        Job(
            name="autonomy",
            schedule="@every 45m",
            callable="cron.jobs:tick_autonomy",
            description="Self-directed agency: Zara reflects + may act on her own (gated by ZARA_AUTONOMY=1; cooldown + quiet-hours bounded)",
            timeout_seconds=600.0,
            retry=RetryPolicy(max_attempts=1),
            quiet=QuietHours(start_hour=23, end_hour=8),
            tags=["autonomy", "self-directed", "background"],
        ),
        # Phase 8: idle memory layer maintenance
        memory_idle_job(),
        Job(
            name="anime_alerts",
            schedule="@every 20m",
            callable="tools.anime_alerts:tick_anime_alerts",
            description="Ping Owner when a tracked anime's episode drops",
            timeout_seconds=180.0,
            retry=RetryPolicy(max_attempts=2, backoff_seconds=60.0),
        ),
        Job(
            name="site_monitor",
            schedule="@every 30m",
            callable="cron.site_monitor:tick",
            description="Probe known content sites (manga/manhwa/trendshift/anilist) and announce up/down/added transitions to Owner; state feeds the morning briefing's Site status section.",
            timeout_seconds=120.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["monitoring", "sites", "background"],
        ),
        Job(
            name="receipts_closer",
            schedule="@every 3m",
            callable="cron.receipts_closer:tick",
            description="Gate C: re-check delegated-work claims against real state (git/log/file), re-dispatch unfinished ones (cap 2), ping Owner on stuck. Kill switch ZARA_RECEIPT_CLOSER=0.",
            timeout_seconds=120.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["receipts", "background", "anti-hallucination"],
        ),
        Job(
            name="receipts_auditor",
            schedule="@every 30m",
            callable="cron.receipts_auditor:tick",
            description="Gate D: re-verify OLD verified delegated-work claims against real state; ping Owner if one regressed (reverted commit / deleted file). Grace=2 passes. Kill switch ZARA_RECEIPT_AUDITOR=0.",
            timeout_seconds=120.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["receipts", "background", "anti-hallucination"],
        ),
    ]


#: Fields where a difference between jobs.py and the live registry is worth
#: saying out loud. Deliberately not everything -- `status`, `next_fire_at`
#: and friends are runtime state and differ by design.
_DRIFT_FIELDS = ("timeout_seconds", "schedule")


def _warn_if_drifted(live, want) -> None:
    """Say so when a job's live definition no longer matches the source.

    ensure_seeded skips any job that already exists by name, so an edit to
    jobs.py never reaches a box that has booted before. dreaming's timeout
    was raised 300 -> 600 in source on 2026-07-24 and the live job was still
    300.0 a month later, timing out exactly as the comment said it would.

    Warn, do not overwrite: a live value may have been tuned on purpose.
    """
    for f in _DRIFT_FIELDS:
        a, b = getattr(live, f, None), getattr(want, f, None)
        if a is None or b is None or a == b:
            continue
        logger.warning(
            "cron.jobs: %s.%s drifted — live=%r, jobs.py=%r. The source edit "
            "is NOT applied to an existing registry; update the stored job to "
            "make it take effect.", live.name, f, a, b)


def ensure_seeded(registry, memory) -> int:
    """If the registry is empty, seed it with the 6 default jobs.
    Otherwise leave it alone (operator may have added their own).

    Returns the number of jobs that were *added* (0 if registry was
    non-empty, or all 6 if it was empty).
    """
    bootstrap(memory)
    live = {j.name: j for j in registry.all()}
    existing = set(live)
    added = 0
    for job in default_jobs():
        if job.name in existing:
            _warn_if_drifted(live[job.name], job)
            continue
        registry.add(job)
        added += 1
    if existing and added:
        logger.info(f"cron.jobs: added {added} new default job(s) to existing registry")
    logger.info(f"cron.jobs: seeded registry with {added} default jobs")
    return added
