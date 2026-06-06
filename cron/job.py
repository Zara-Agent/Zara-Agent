"""
job — Job dataclass + supporting types.

A Job is everything the runner needs to fire something on a schedule:
  - id, name, description (so operators can list and reason about jobs)
  - schedule (cron expression or alias)
  - the callable to run
  - retry policy on failure
  - quiet hours (skip firing during certain hours, e.g. 11pm-8am)
  - LLM config (model, temperature, num_ctx) — used when the callable
    hits the LLM
  - timeout, coalesce window
  - enabled flag (pause without deleting)

The callable is a string path of the form "module:function" — the runner
imports and calls it.  This keeps Job instances JSON-serializable for
the registry, and means we can edit the implementation without
re-saving the job.
"""

from __future__ import annotations

import enum
import json
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Awaitable, Optional


# ---------------------------------------------------------------------------
# Supporting types
# ---------------------------------------------------------------------------

class JobStatus(str, enum.Enum):
    """Lifecycle status of a job (used for registry listing, not for
    in-flight state — that's tracked per-run in History)."""
    ACTIVE = "active"
    PAUSED = "paused"
    DISABLED = "disabled"


@dataclass
class RetryPolicy:
    """How to handle a failed run."""
    max_attempts: int = 1             # 1 = no retry
    backoff_seconds: float = 30.0     # base delay between attempts
    backoff_factor: float = 2.0       # exponential: 30, 60, 120, ...
    max_backoff: float = 600.0        # cap

    def delay_for(self, attempt: int) -> float:
        """attempt is 1-based; attempt=1 returns the base delay
        (between first and second tries)."""
        d = self.backoff_seconds * (self.backoff_factor ** (attempt - 1))
        return min(d, self.max_backoff)


@dataclass
class QuietHours:
    """Skip firing during these hours (24h clock, local time)."""
    start_hour: int = 23
    end_hour: int = 8
    # Convention: if start > end, the window crosses midnight
    # (e.g. 23 -> 8 means 11pm through 8am).  If start == end, no quiet.

    def is_quiet(self, hour: int) -> bool:
        if self.start_hour == self.end_hour:
            return False
        if self.start_hour < self.end_hour:
            return self.start_hour <= hour < self.end_hour
        # crosses midnight
        return hour >= self.start_hour or hour < self.end_hour


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------

_CALLABLE_RE = re.compile(r"^([\w.]+):([\w]+)$")


def _validate_callable(s: str) -> None:
    if not _CALLABLE_RE.match(s):
        raise ValueError(
            f"callable must be 'module:function', got {s!r}"
        )


def new_job_id() -> str:
    return f"job_{int(time.time())}_{uuid.uuid4().hex[:8]}"


@dataclass
class Job:
    """A scheduled task."""
    name: str
    schedule: str                       # cron expression or @alias
    callable: str                       # "module:function" form
    id: str = field(default_factory=new_job_id)
    description: str = ""
    status: JobStatus = JobStatus.ACTIVE
    enabled: bool = True
    timeout_seconds: float = 300.0
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    quiet: Optional[QuietHours] = None
    model: Optional[str] = None         # override OLLAMA default
    temperature: Optional[float] = None # override default
    num_ctx: Optional[int] = None
    coalesce_window_seconds: int = 0    # if N firings missed, run once
    # Free-form tags/notes (operators can use to group or annotate)
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.name or not self.name.strip():
            raise ValueError("Job.name is required")
        _validate_callable(self.callable)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.coalesce_window_seconds < 0:
            raise ValueError("coalesce_window_seconds must be >= 0")

    # ---- serialization ----

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        if self.quiet is not None:
            # QuietHours is already a dict via asdict
            pass
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Job":
        d = dict(d)  # copy
        d["status"] = JobStatus(d.get("status", "active"))
        if d.get("retry") is not None:
            d["retry"] = RetryPolicy(**d["retry"])
        if d.get("quiet") is not None:
            d["quiet"] = QuietHours(**d["quiet"])
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Job":
        return cls.from_dict(json.loads(s))

    # ---- schedule helpers ----

    def is_quiet_now(self, hour: int) -> bool:
        return self.quiet.is_quiet(hour) if self.quiet else False
