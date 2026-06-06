"""
registry — load/save/lookup job definitions.

A thin layer over History's jobs table that handles:
  - serialization (Job <-> JSON payload)
  - lookup by id / name / tag
  - enable/disable/toggle
  - listing (for /cron list in Telegram)

The runner uses Registry to get the active set of jobs at startup, then
re-queries History for any DB-only updates.
"""

from __future__ import annotations

import sqlite3
from typing import Iterator, Optional

from .job import Job, JobStatus
from .history import History


class Registry:
    """Loads/saves jobs via History.  In-memory cache for fast lookups."""

    def __init__(self, history: History):
        self.history = history
        self._cache: dict[str, Job] = {}
        self.reload()

    def reload(self):
        """Refresh the in-memory cache from the DB."""
        self._cache.clear()
        for row in self.history.list_jobs():
            try:
                import json
                payload = json.loads(row["payload"])
                job = Job.from_dict(payload)
                self._cache[job.id] = job
            except Exception as e:
                # Skip broken jobs but log
                import logging
                logging.getLogger(__name__).warning(
                    f"registry: skipping broken job {row['id']!r}: {e}"
                )

    # ---- CRUD ----

    def add(self, job: Job):
        self.history.upsert_job(
            job_id=job.id,
            name=job.name,
            schedule=job.schedule,
            payload=job.to_json(),
            status=job.status.value,
            enabled=job.enabled,
        )
        self._cache[job.id] = job

    def update(self, job: Job):
        self.add(job)  # upsert

    def remove(self, job_id: str) -> bool:
        if job_id in self._cache:
            del self._cache[job_id]
        self.history.delete_job(job_id)
        return True

    def get(self, job_id: str) -> Optional[Job]:
        return self._cache.get(job_id)

    def find_by_name(self, name: str) -> Optional[Job]:
        for j in self._cache.values():
            if j.name == name:
                return j
        return None

    def with_tag(self, tag: str) -> list[Job]:
        return [j for j in self._cache.values() if tag in j.tags]

    def all(self) -> list[Job]:
        return list(self._cache.values())

    def active(self) -> list[Job]:
        return [j for j in self._cache.values() if j.enabled and j.status == JobStatus.ACTIVE]

    def __iter__(self) -> Iterator[Job]:
        return iter(self._cache.values())

    def __len__(self) -> int:
        return len(self._cache)

    # ---- lifecycle helpers ----

    def set_enabled(self, job_id: str, enabled: bool):
        j = self.get(job_id)
        if j is None:
            return
        j.enabled = enabled
        self.add(j)

    def toggle(self, job_id: str) -> bool:
        """Toggle enabled; return new state."""
        j = self.get(job_id)
        if j is None:
            return False
        self.set_enabled(job_id, not j.enabled)
        return j.enabled
