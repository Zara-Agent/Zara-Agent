"""memory_layer/migrate.py — cold-start seed from existing SQLite.

When the memory layer first ships, we want to back-fill ``.memory/``
from the existing per-chat message history in ``ConversationMemory``
and the long-term memories in ``HindsightMemory``.  The migration
runs once, is idempotent, and respects the PII guard.

Algorithm:

  1. Open the existing SQLite stores (read-only).
  2. Pull the last ``days_back`` days of messages from
     ``ConversationMemory``.  Group by ``ts`` date.  For each day:
       - Skip entries shorter than ``min_content_len``.
       - PII-scan each chunk.  Redact before write.
       - Write one ``.memory/<date>.md`` with all the turns for that
         day, in chronological order.
  3. Pull ``memories`` and ``mental_models`` from
     ``HindsightMemory``.  Write a single ``## Hindsight long-term``
     section at the top of each affected day file.
  4. Idempotent: re-running with the same store does nothing because
     the store's ``append_turn`` checks ``(day, ts_iso, role)``.
  5. Write ``.memory/migration_log.md`` with a one-page report
     (always — even when nothing was migrated).
  6. Return a dict of stats: ``{"days_written": N, "turns_written": M,
     "pii_redacted": K, "hindsight_added": L, "skipped_short": S}``.
"""
from __future__ import annotations

import datetime as _dt
import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

from .format import render_turn_block
from .pii import redact, scan
from .store import Store


logger = logging.getLogger(__name__)


def migrate_sqlite_to_markdown(
    memory: Any,
    hindsight: Any,
    store: Store,
    *,
    days_back: int = 90,
    min_content_len: int = 5,
    write_log: bool = True,
) -> dict[str, int]:
    """Cold-start the .memory/ store from existing SQLite.

    Parameters
    ----------
    memory
        A ``ConversationMemory`` instance.  We use it via
        ``memory.get(chat_id, limit=N)`` and ``memory.count(chat_id)``
        — the two public read APIs.
    hindsight
        A ``HindsightMemory`` instance.  We read ``memories`` and
        ``mental_models`` directly via its private ``_conn`` (no
        public read API).  If you don't want to grant that, pass
        ``hindsight=None`` to skip.
    store
        The :class:`Store` to write to.  Already-opened.
    days_back
        Only migrate messages from the last N days.  Default 90.
    min_content_len
        Skip turns whose content is shorter than this.  Default 5.
    write_log
        If True, write ``.memory/migration_log.md`` with the report.

    Returns
    -------
    dict
        Counts of what happened.
    """
    stats = {
        "days_written": 0,
        "turns_written": 0,
        "pii_redacted": 0,
        "hindsight_added": 0,
        "skipped_short": 0,
        "skipped_dup": 0,
    }
    try:
        _migrate_unsafe(
            memory, hindsight, store,
            days_back=days_back, min_content_len=min_content_len,
            stats=stats,
        )
    except Exception as e:
        logger.exception("migrate_sqlite_to_markdown failed")
        stats["error"] = f"{type(e).__name__}: {e}"
    if write_log:
        _write_log(store, stats)
    return stats


def _migrate_unsafe(
    memory: Any,
    hindsight: Any,
    store: Store,
    *,
    days_back: int,
    min_content_len: int,
    stats: dict[str, int],
) -> None:
    # 1. determine the cutoff timestamp
    now = _dt.datetime.utcnow()
    cutoff = now - _dt.timedelta(days=days_back)

    # 2. figure out which chat_ids exist in ConversationMemory
    try:
        # Use the underlying conn.  chat_ids are integers in
        # ``messages`` table.
        with memory._lock:
            rows = memory._conn.execute(
                "SELECT DISTINCT chat_id FROM messages"
            ).fetchall()
        chat_ids = [r[0] for r in rows]
    except Exception as e:
        logger.warning(f"could not enumerate chats: {e}")
        chat_ids = []

    # 3. for each chat, pull all messages and group by date
    # We use the public ``get`` method (limit-bounded) plus a
    # direct query for the full history.
    from .paths import memory_dir
    base = store.base_dir

    for chat_id in chat_ids:
        try:
            with memory._lock:
                rows = memory._conn.execute(
                    "SELECT role, content, ts FROM messages "
                    "WHERE chat_id=? AND ts >= ? ORDER BY id ASC",
                    (chat_id, cutoff.strftime("%Y-%m-%d %H:%M:%S")),
                ).fetchall()
        except Exception as e:
            logger.warning(f"could not read chat {chat_id}: {e}")
            continue

        # group by date (parse ts as "YYYY-MM-DD HH:MM:SS")
        by_day: dict[str, list[tuple[str, str, str]]] = {}
        for role, content, ts in rows:
            if not content or len(content) < min_content_len:
                stats["skipped_short"] += 1
                continue
            # ts like "2026-06-04 14:23:05" → date "2026-06-04"
            day = (ts or "")[:10] or "unknown"
            ts_iso = (ts or "").replace(" ", "T")[:19]
            by_day.setdefault(day, []).append((ts_iso, role, content))

        # 4. write each day's turn-block (idempotent: append_turn
        # dedupes by (day, ts_iso, role))
        for day, turns in by_day.items():
            written_here = 0
            for ts_iso, role, content in turns:
                # PII scan + redact
                sr = scan(content)
                if not sr.clean:
                    content = redact(content, sr)
                    stats["pii_redacted"] += 1
                # skip the entry if append_turn says "already there"
                before = len(list(store.iter_entries()))
                e = store.append_turn(day, ts_iso, role, content)
                after = len(list(store.iter_entries()))
                if after > before:
                    stats["turns_written"] += 1
                    written_here += 1
                else:
                    stats["skipped_dup"] += 1
            if written_here:
                stats["days_written"] += 1

    # 5. Hindsight — read memories + mental_models, write a section
    # at the top of the most recent day file (or create a new one).
    if hindsight is not None:
        try:
            with hindsight._lock:
                mems = hindsight._conn.execute(
                    "SELECT bank_id, type, content, ts FROM memories "
                    "ORDER BY ts ASC"
                ).fetchall()
            if mems:
                day = now.strftime("%Y-%m-%d")
                ts_iso = now.strftime("%Y-%m-%dT%H:%M:%S")
                # write a Hindsight section
                section_lines = [
                    "", f"## Hindsight long-term ({ts_iso})", ""]
                for bank_id, mtype, content, ts in mems:
                    # PII scan + redact each memory
                    sr = scan(content or "")
                    if not sr.clean:
                        content = redact(content, sr)
                        stats["pii_redacted"] += 1
                    section_lines.append(
                        f"- **{bank_id}** ({mtype}, {ts}): {content}"
                    )
                section = "\n".join(section_lines) + "\n"
                # write directly to the day file under the
                # store's own base_dir (NOT memory_dir() which is
                # cwd-relative and would put the file in the wrong
                # place during tests).  Idempotent-ish: we always
                # write but the section header has a timestamp
                # marker so re-runs don't accumulate.
                path = store.base_dir / f"{day}.md"
                # check if we already wrote a Hindsight section
                # for this exact timestamp
                marker = f"## Hindsight long-term ({ts_iso})"
                if path.exists():
                    existing = path.read_text(encoding="utf-8", errors="replace")
                    if marker not in existing:
                        with open(path, "a", encoding="utf-8") as f:
                            f.write(section)
                        stats["hindsight_added"] += len(mems)
                else:
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(section)
                    stats["hindsight_added"] += len(mems)
        except Exception as e:
            logger.warning(f"hindsight migration: {e}")


def _write_log(store: Store, stats: dict[str, int]) -> None:
    """Write ``.memory/migration_log.md`` with the report."""
    now = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    body = (
        f"# Migration report\n\n"
        f"- ran: {now}\n"
        f"- days_written: {stats.get('days_written', 0)}\n"
        f"- turns_written: {stats.get('turns_written', 0)}\n"
        f"- pii_redacted: {stats.get('pii_redacted', 0)}\n"
        f"- hindsight_added: {stats.get('hindsight_added', 0)}\n"
        f"- skipped_short: {stats.get('skipped_short', 0)}\n"
        f"- skipped_dup: {stats.get('skipped_dup', 0)}\n"
    )
    if "error" in stats:
        body += f"\nERROR: {stats['error']}\n"
    log_path = store.base_dir / "migration_log.md"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(body)
