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

import logging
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
    """Fire a proactive ping if any chat is due."""
    if _proactive_messenger is None:
        return "skipped (not bootstrapped)"
    await _proactive_messenger.tick()
    return "ok"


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


async def tick_dreaming() -> str:
    """Check if dreaming should fire (post-sleep + 15m quiet)."""
    if _dreaming is None:
        return "skipped (not bootstrapped)"
    await _dreaming.tick()
    return "ok"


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


# ---------------------------------------------------------------------------
# Default job factory
# ---------------------------------------------------------------------------

def default_jobs() -> list[Job]:
    """Build the 7 default Job instances (6 proactive + 1 memory_idle).
    Call this to seed the cron registry on first start.  Schedules
    match the original loop behaviors (see module docstring)."""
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
            description="Search + auto-apply to jobs (only fires 00-04h)",
            timeout_seconds=600.0,
            retry=RetryPolicy(max_attempts=1),
            tags=["jobs", "nightly", "user-facing"],
        ),
        Job(
            name="dreaming",
            schedule="@every 5m",
            callable="cron.jobs:tick_dreaming",
            description="Cognitive reflection / memory consolidation (post-sleep only)",
            timeout_seconds=300.0,
            retry=RetryPolicy(max_attempts=1),
            quiet=QuietHours(start_hour=8, end_hour=23),  # only fires at night
            tags=["memory", "dreaming", "background"],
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
        # Phase 8: idle memory layer maintenance
        memory_idle_job(),
    ]


def ensure_seeded(registry, memory) -> int:
    """If the registry is empty, seed it with the 6 default jobs.
    Otherwise leave it alone (operator may have added their own).

    Returns the number of jobs that were *added* (0 if registry was
    non-empty, or all 6 if it was empty).
    """
    bootstrap(memory)
    existing = {j.name for j in registry.all()}
    if existing:
        logger.info(f"cron.jobs: registry already has {len(existing)} jobs, not seeding defaults")
        return 0
    added = 0
    for job in default_jobs():
        registry.add(job)
        added += 1
    logger.info(f"cron.jobs: seeded registry with {added} default jobs")
    return added
