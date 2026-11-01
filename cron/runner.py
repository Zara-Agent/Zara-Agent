"""
runner — async engine that wakes up, finds due jobs, runs them.

Algorithm:
  1. On start, load jobs from Registry.
  2. For each job, compute next_fire() and sleep until the soonest one.
  3. When a job's fire time arrives, call its callable with retry policy.
  4. If the job's coalesce_window is set and multiple firings were
     missed (e.g. bot was down), run once and skip the rest.
  5. Respect quiet_hours (skip firing but still advance the schedule).
  6. After every fire, prune the history table.

Two sleep strategies:
  - "lifecycle" (default): one sleep, wake when ANY job is due.
  - "tick": sleep 30s, scan all jobs each tick.  Simpler; less precise.

We use the lifecycle approach because cron jobs often want sub-minute
accuracy (e.g. "every 5m" should fire at :00, :05, :10, ...).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import time
import traceback
from datetime import datetime
from typing import Optional

from .job import Job, JobStatus, RetryPolicy
from .registry import Registry
from .history import History
from .schedule import parse_schedule, next_fire_after, CronError


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Callable resolution
# ---------------------------------------------------------------------------

_CALLABLE_CACHE: dict[str, object] = {}


def _resolve_callable(path: str):
    """Resolve "module:function" to a Python object.  Cached."""
    if path in _CALLABLE_CACHE:
        return _CALLABLE_CACHE[path]
    if ":" not in path:
        raise ValueError(f"callable must be 'module:function', got {path!r}")
    mod_name, _, fn_name = path.partition(":")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(f"could not import {mod_name!r} for job {path!r}: {e}") from e
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise AttributeError(f"{mod_name!r} has no attribute {fn_name!r}")
    _CALLABLE_CACHE[path] = fn
    return fn


# ---------------------------------------------------------------------------
# Per-job state
# ---------------------------------------------------------------------------

class _JobState:
    """Mutable per-job state held by the runner."""
    __slots__ = ("job", "next_fire_at", "last_attempt_at")

    def __init__(self, job: Job, next_fire_at: float):
        self.job = job
        self.next_fire_at = next_fire_at
        self.last_attempt_at: float = 0.0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class Runner:
    """Async scheduler loop.  One Runner per process."""

    def __init__(self, registry: Registry, history: History, *,
                 wake_ahead_seconds: float = 1.0,
                 tick_seconds: float = 30.0):
        self.registry = registry
        self.history = history
        self.wake_ahead = wake_ahead_seconds
        self.tick = tick_seconds
        self._states: dict[str, _JobState] = {}
        self._running = False
        self._stop_event: Optional[asyncio.Event] = None
        # Per-job locks so two firings of the same job don't collide
        self._job_locks: dict[str, asyncio.Lock] = {}
        # Allow callers to subscribe to events (for the gateway dashboard)
        self.on_fire = None  # callable: (job, run_id, status) -> None
        # Populate _states from registry immediately so callers can
        # introspect before start().
        self.reload()

    # ---- lifecycle ----

    async def start(self):
        """Begin scheduling.  Returns when stop() is called."""
        self._running = True
        self._stop_event = asyncio.Event()
        self._refresh_states()
        logger.info(f"runner started with {len(self._states)} jobs")
        try:
            await self._loop()
        finally:
            self._running = False
            logger.info("runner stopped")

    async def stop(self):
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()

    def reload(self):
        """Re-read jobs from the registry.  Drops removed, adds new,
        keeps existing state for unchanged jobs."""
        self._refresh_states()

    def _refresh_states(self):
        old = self._states
        new_states: dict[str, _JobState] = {}
        for job in self.registry.all():
            try:
                sched = parse_schedule(job.schedule)
            except CronError as e:
                logger.error(f"job {job.id} ({job.name!r}) has bad schedule {job.schedule!r}: {e}")
                continue
            if job.id in old:
                # Re-use state but recompute next_fire if schedule changed
                st = old[job.id]
                if st.job.schedule != job.schedule:
                    st.next_fire_at = _to_ts(next_fire_after(datetime.now(), sched))
                st.job = job
                new_states[job.id] = st
            else:
                new_states[job.id] = _JobState(
                    job=job,
                    next_fire_at=_to_ts(next_fire_after(datetime.now(), sched)),
                )
        self._states = new_states
        # Prune locks for removed jobs
        for jid in list(self._job_locks):
            if jid not in self._states:
                del self._job_locks[jid]

    # ---- main loop ----

    async def _loop(self):
        while self._running:
            now = time.time()
            due = self._due_jobs(now)
            if due:
                # Fire them in parallel
                await asyncio.gather(
                    *[self._fire(state) for state in due],
                    return_exceptions=True,
                )
                # Recompute next_fire for each
                for state in due:
                    self._reschedule(state)
                continue
            # Nothing due — sleep until the soonest one, but at most `tick`
            next_at = min(
                (s.next_fire_at for s in self._states.values()),
                default=now + self.tick,
            )
            sleep_for = max(0.0, min(next_at - now - self.wake_ahead, self.tick))
            if sleep_for <= 0:
                # Either something has a stale past next_fire (e.g. a job
                # is disabled and we should still reschedule it) or we're
                # busy-looping.  Reschedule all stale ones and yield to
                # the event loop so other coroutines can run.
                stale = [s for s in self._states.values() if s.next_fire_at <= now]
                for st in stale:
                    self._reschedule(st)
                await asyncio.sleep(0.01)
                continue
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
                # If we get here, stop() was called
                return
            except asyncio.TimeoutError:
                pass  # normal wakeup

    def _due_jobs(self, now: float) -> list[_JobState]:
        due = []
        for st in self._states.values():
            if not st.job.enabled or st.job.status != JobStatus.ACTIVE:
                continue
            if st.next_fire_at <= now:
                # Check quiet hours
                if st.job.is_quiet_now(datetime.now().hour):
                    # Skip this firing, advance to the next
                    self._reschedule(st)
                    continue
                due.append(st)
        return due

    def _reschedule(self, st: _JobState):
        try:
            sched = parse_schedule(st.job.schedule)
            st.next_fire_at = _to_ts(next_fire_after(datetime.now(), sched))
        except CronError as e:
            logger.error(f"reschedule failed for {st.job.id}: {e}")
            st.next_fire_at = time.time() + 3600  # try again in an hour

    # ---- firing ----

    def _prune(self, job) -> None:
        """Keep this job's run history bounded.

        History.prune() existed with keep_runs=50 and was called NOWHERE in
        production -- its only caller was tests/test_cron.py. The result was
        288,136 run rows and a 51MB cron.db on a 6.9G card, one job holding
        74,541 of them. Pruning here is one DELETE against the job that just
        ran, rather than a periodic sweep over everything.

        Never raises: a failure to prune must not turn a successful job into
        a failed one.
        """
        try:
            self.history.prune(job.id)
        except Exception:                                      # noqa: BLE001
            logger.debug("cron: prune failed for %s", job.name, exc_info=True)

    async def _fire(self, state: _JobState):
        """Execute a single firing of a job, with retries."""
        job = state.job
        # Coalesce: if last_attempt was > coalesce_window ago and we missed
        # N firings, run once anyway.
        if job.coalesce_window_seconds > 0 and state.last_attempt_at > 0:
            gap = time.time() - state.last_attempt_at
            if gap > job.coalesce_window_seconds * 2:
                logger.info(
                    f"job {job.name!r} coalescing: gap {gap:.0f}s > {job.coalesce_window_seconds * 2}s"
                )

        # Per-job lock
        lock = self._job_locks.setdefault(job.id, asyncio.Lock())
        async with lock:
            run_id = self.history.start_run(job.id)
            state.last_attempt_at = time.time()
            attempts = 0
            last_err = ""
            log_lines: list[str] = []
            try:
                fn = _resolve_callable(job.callable)
            except Exception as e:
                self.history.finish_run(
                    run_id, status="failed", attempts=0,
                    error=f"could not resolve callable: {e}",
                )
                if self.on_fire:
                    try: self.on_fire(job, run_id, "failed")
                    except Exception: pass
                return

            policy = job.retry or RetryPolicy()
            for attempt in range(1, policy.max_attempts + 1):
                attempts = attempt
                try:
                    log_lines.append(f"attempt {attempt} starting")
                    result = await asyncio.wait_for(
                        _call_maybe_async(fn),
                        timeout=job.timeout_seconds,
                    )
                    # Capture the job's return value (e.g. autonomy's
                    # "acted=True :: …", reminders' "agents: …") so the
                    # run history is actually diagnosable instead of an
                    # opaque "ok" for every job.
                    detail = str(result).strip() if result is not None else ""
                    log_lines.append(
                        f"attempt {attempt} ok"
                        + (f": {detail[:300]}" if detail else "")
                    )
                    self.history.finish_run(
                        run_id, status="ok", attempts=attempts,
                        log="\n".join(log_lines),
                    )
                    self._prune(job)
                    if self.on_fire:
                        try: self.on_fire(job, run_id, "ok")
                        except Exception: pass
                    return
                except asyncio.TimeoutError:
                    # 2026-10-03: name what was still running. A bare
                    # "timeout after 600s" on the `dreaming` job told us
                    # nothing for weeks, because tick_dreaming() chains four
                    # nightlies (consolidation -> jobrank -> selfimprove) and
                    # the log never said which one stalled. `fn` is the actual
                    # job coroutine; report its name so the next failure is
                    # diagnosable from the log line alone.
                    _where = getattr(fn, "__qualname__", None) or getattr(
                        fn, "__name__", repr(fn))
                    last_err = (f"timeout after {job.timeout_seconds}s "
                                f"(still inside {_where})")
                    log_lines.append(last_err)
                    logger.error(
                        "cron.jobs: job %r timed out after %.0fs inside %s "
                        "— consider raising timeout_seconds or making that "
                        "stage return early",
                        job.name, job.timeout_seconds, _where)
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    log_lines.append(last_err)
                    logger.debug(traceback.format_exc())

                # Should we retry?
                if attempt >= policy.max_attempts:
                    break
                delay = policy.delay_for(attempt)
                log_lines.append(f"retrying in {delay:.1f}s")
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    return  # stop requested
                except asyncio.TimeoutError:
                    pass

            # All attempts failed
            self.history.finish_run(
                run_id, status="failed", attempts=attempts,
                error=last_err, log="\n".join(log_lines),
            )
            self._prune(job)
            if self.on_fire:
                try: self.on_fire(job, run_id, "failed")
                except Exception: pass
            logger.error(f"job {job.name!r} failed after {attempts} attempt(s): {last_err}")

    # ---- introspection ----

    def status(self) -> list[dict]:
        """Return a snapshot of all jobs' state (for /cron list)."""
        out = []
        for st in self._states.values():
            out.append({
                "id": st.job.id,
                "name": st.job.name,
                "schedule": st.job.schedule,
                "enabled": st.job.enabled,
                "status": st.job.status.value,
                "next_fire_at": st.next_fire_at,
                "next_fire_human": datetime.fromtimestamp(st.next_fire_at).isoformat(timespec="seconds"),
                "callable": st.job.callable,
                "tags": list(st.job.tags),
                "last_run": self.history.latest_run(st.job.id),
            })
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_ts(dt: datetime) -> float:
    return dt.timestamp()


async def _call_maybe_async(fn):
    """Call `fn`.  If it returns a coroutine, await it.  If it returns
    a regular value, return that.  Handles both sync and async callables
    so the Job callable can be either."""
    result = fn()
    if asyncio.iscoroutine(result):
        return await result
    return result
