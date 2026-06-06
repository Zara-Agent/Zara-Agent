"""
cron — unified scheduler for Zara.

What this replaces: the 5 ad-hoc background loops in `proactive.py`
(ProactiveMessenger, ChannelMonitor, NightlyJobApplier,
SensoryAutonomyLoop, DreamingLoop, RoutineSchedulerLoop).  Each of those
classes was doing ~80% the same thing with ~20% variation.  This package
makes the variation explicit and testable.

Module layout:
    schedule   — parse 5-field cron + aliases into a next-fire() function
    job        — Job dataclass: name, schedule, callable, model config, etc.
    history    — SQLite-backed run history (last N runs per job)
    runner     — async engine that wakes up, fires due jobs, handles retries
    registry   — load/save/lookup job definitions from cron.db
    __init__   — package init, re-exports

Wire format for jobs in cron.db is JSON (one row per job, plus a runs
table for history).  No ORM — raw sqlite3 keeps the dep tree small.
"""

from .schedule import (
    parse_schedule,
    next_fire_after,
    CronError,
    is_valid_field,
    expand_field,
    ALIASES,
)
from .job import (
    Job,
    RetryPolicy,
    QuietHours,
    JobStatus,
    new_job_id,
)
from .history import History
from .registry import Registry
from .runner import Runner

__all__ = [
    "parse_schedule",
    "next_fire_after",
    "CronError",
    "is_valid_field",
    "expand_field",
    "ALIASES",
    "Job",
    "RetryPolicy",
    "QuietHours",
    "JobStatus",
    "new_job_id",
    "History",
    "Registry",
    "Runner",
]
