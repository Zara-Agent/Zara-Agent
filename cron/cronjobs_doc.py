"""cron/cronjobs_doc.py — regenerate .memory/bootstrap/cronjobs.md from reality.

That file was written by hand on 2026-06-06 and never touched again. It listed
three jobs ("Morning check-in", "Memory archive", "Dream / consolidate"), all
with Last Run "—" and Status "pending", while the runner was actually loading
twelve. Since bootstrap/*.md is injected into Zara's prompt, she has been
answering questions about her own schedule from a two-month-old fiction.

Nothing hand-maintained inside her memory stays true. This derives the file
from the live registry plus the run history in cron.db, so it cannot drift.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_HEADER = """# Cron Jobs

Auto-generated from the live cron registry — do not edit by hand, it is
overwritten. Last refreshed: {stamp}

"""


def _run_history(db_path: Path) -> dict[str, tuple[str, str]]:
    """{job_name: (last_run_local, status)} from the most recent run of each."""
    out: dict[str, tuple[str, str]] = {}
    if not db_path.exists() or db_path.stat().st_size == 0:
        return out
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "select j.name, r.started_at, r.status from runs r "
                "join jobs j on j.id = r.job_id "
                "where r.id in (select max(id) from runs group by job_id)"
            ).fetchall()
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        logger.debug("cronjobs_doc: could not read run history: %s", e)
        return out
    for name, started, status in rows:
        when = "—"
        try:
            when = datetime.fromtimestamp(float(started)).strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            pass
        out[name] = (when, status or "?")
    return out


def render(jobs, db_path: Path) -> str:
    """`jobs` is an iterable of objects with .name/.schedule/.description."""
    hist = _run_history(db_path)
    rows = []
    for j in jobs:
        name = getattr(j, "name", "?")
        sched = str(getattr(j, "schedule", "?") or "?")
        # A callable schedule (german_tutor uses one) has no readable form.
        if not isinstance(getattr(j, "schedule", None), str):
            sched = "dynamic"
        last, status = hist.get(name, ("—", "not yet run"))
        desc = (getattr(j, "description", "") or "").strip()
        rows.append((name, sched, last, status, desc))

    if not rows:
        return _HEADER.format(stamp=time.strftime("%Y-%m-%d %H:%M")) + \
            "_(no jobs registered)_\n"

    # Markdown table: Telegram won't render it, but this file is read into her
    # prompt as text, and the model parses a pipe table fine. When she quotes a
    # schedule *to* him she should use a fenced block — see tools.md.
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    head = f"| {'Job'.ljust(w[0])} | {'Schedule'.ljust(w[1])} | {'Last run'.ljust(w[2])} | {'Status'.ljust(w[3])} | What it does |"
    sep = f"|{'-' * (w[0] + 2)}|{'-' * (w[1] + 2)}|{'-' * (w[2] + 2)}|{'-' * (w[3] + 2)}|---|"
    body = "\n".join(
        f"| {n.ljust(w[0])} | {s.ljust(w[1])} | {l.ljust(w[2])} | {st.ljust(w[3])} | {d} |"
        for n, s, l, st, d in rows)
    return (_HEADER.format(stamp=time.strftime("%Y-%m-%d %H:%M"))
            + head + "\n" + sep + "\n" + body + "\n")


def refresh(jobs, *, bootstrap_dir=None, db_path=None) -> str | None:
    """Rewrite cronjobs.md. Returns the path written, or None on failure.

    Never raises: a docs refresh must not be able to stop the cron runner from
    starting.
    """
    try:
        from core.config import DATA_DIR
        if db_path is None:
            db_path = Path(DATA_DIR) / "cron.db"
        if bootstrap_dir is None:
            from memory_layer.paths import memory_dir
            bootstrap_dir = Path(memory_dir()) / "bootstrap"
        bootstrap_dir = Path(bootstrap_dir)
        if not bootstrap_dir.is_dir():
            logger.debug("cronjobs_doc: no bootstrap dir at %s", bootstrap_dir)
            return None
        target = bootstrap_dir / "cronjobs.md"
        text = render(jobs, Path(db_path))
        prev = target.read_text(encoding="utf-8") if target.exists() else ""
        # Only the timestamp changes on a no-op run; skip the write so the
        # memory backup doesn't see a diff every restart.
        if prev.split("\n", 4)[-1:] == text.split("\n", 4)[-1:] and prev:
            return str(target)
        target.write_text(text, encoding="utf-8")
        logger.info("cronjobs.md refreshed (%d jobs)", len(list(jobs)))
        return str(target)
    except Exception as e:  # noqa: BLE001
        logger.warning("cronjobs_doc refresh failed: %s", e)
        return None
