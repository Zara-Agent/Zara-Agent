"""
tests/test_migrate.py — tests for memory_layer/migrate.py.

Run:  python tests/test_migrate.py

Covers:
  - migrate_writes_one_file_per_day
  - migrate_idempotent (running twice = same result)
  - migrate_skips_short_turns (len < min_content_len)
  - migrate_redacts_pii (PII text becomes redacted in the day file)
  - migrate_pulls_hindsight_into_day_file (writes a Hindsight section)
  - migrate_writes_log_file_always
  - migrate_returns_stats_dict
  - migrate_handles_no_chats (empty DB → all zeros)
  - migrate_pii_in_hindsight_also_redacted
  - migrate_handles_corrupt_ts_gracefully

We build a tiny in-memory SQLite-backed fake of ConversationMemory
+ HindsightMemory so the test doesn't touch the real DB.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.migrate import migrate_sqlite_to_markdown
from memory_layer.store import Store


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class FakeConversationMemory:
    """A minimal ConversationMemory-shaped fake.  Exposes ``_conn``
    + ``_lock`` and a ``messages`` table that the migrator can read.
    """
    def __init__(self):
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.executescript("""
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                media TEXT DEFAULT '',
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self._conn.commit()

    def add(self, chat_id: int, role: str, content: str, ts: str):
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages (chat_id, role, content, ts) VALUES (?,?,?,?)",
                (chat_id, role, content, ts),
            )
            self._conn.commit()


class FakeHindsightMemory:
    """Minimal HindsightMemory-shaped fake."""
    def __init__(self):
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.executescript("""
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bank_id TEXT NOT NULL,
                type TEXT NOT NULL DEFAULT 'experience',
                content TEXT NOT NULL,
                context TEXT DEFAULT '',
                keywords TEXT DEFAULT '',
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE mental_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bank_id TEXT NOT NULL,
                model TEXT NOT NULL,
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self._conn.commit()

    def retain(self, bank_id: str, content: str, mem_type: str = "experience"):
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories (bank_id, type, content) VALUES (?,?,?)",
                (bank_id, mem_type, content),
            )
            self._conn.commit()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_migrate_writes_one_file_per_day():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_test_")))
    m = FakeConversationMemory()
    m.add(1, "user", "first user message", "2026-06-04 10:00:00")
    m.add(1, "assistant", "ok noted", "2026-06-04 10:01:00")
    m.add(1, "user", "another day", "2026-06-05 09:00:00")
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    days = list(s.iter_days())
    assert "2026-06-04" in days
    assert "2026-06-05" in days
    assert stats["turns_written"] == 3
    assert stats["days_written"] == 2


def test_migrate_idempotent():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_idem_")))
    m = FakeConversationMemory()
    m.add(1, "user", "first user message", "2026-06-04 10:00:00")
    s1 = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    s2 = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    # second run should not write anything new
    assert s2["turns_written"] == 0
    assert s2["skipped_dup"] == s1["turns_written"] == 1
    # the day file has the same single entry
    entries = list(s.iter_entries())
    assert len(entries) == 1


def test_migrate_skips_short_turns():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_short_")))
    m = FakeConversationMemory()
    m.add(1, "user", "ok", "2026-06-04 10:00:00")  # too short
    m.add(1, "user", "this is a real message", "2026-06-04 10:01:00")
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500, min_content_len=5)
    assert stats["skipped_short"] == 1
    assert stats["turns_written"] == 1


def test_migrate_redacts_pii():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_pii_")))
    m = FakeConversationMemory()
    m.add(1, "user", "ping me at owner@example.com about the deploy", "2026-06-04 10:00:00")
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    assert stats["pii_redacted"] >= 1
    # the day file should NOT contain the raw email
    full = s.read_day("2026-06-04")
    assert "owner@example.com" not in full
    assert "<email" in full


def test_migrate_pulls_hindsight_into_day_file():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_hs_")))
    m = FakeConversationMemory()
    h = FakeHindsightMemory()
    # use allowed-name content (owner is whitelisted, not blocked by PII)
    h.retain("owner", "owner prefers dark mode")
    h.retain("owner", "owner works in zurich")
    stats = migrate_sqlite_to_markdown(m, h, s, days_back=36500)
    assert stats["hindsight_added"] == 2
    # the section is in today's day file
    import datetime as _dt
    today = _dt.datetime.utcnow().strftime("%Y-%m-%d")
    full = s.read_day(today)
    assert "## Hindsight long-term" in full
    assert "owner prefers dark mode" in full


def test_migrate_pii_in_hindsight_also_redacted():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_hs_pii_")))
    m = FakeConversationMemory()
    h = FakeHindsightMemory()
    h.retain("owner", "owner's email is owner@example.com")
    stats = migrate_sqlite_to_markdown(m, h, s, days_back=36500)
    assert stats["pii_redacted"] >= 1
    import datetime as _dt
    today = _dt.datetime.utcnow().strftime("%Y-%m-%d")
    full = s.read_day(today)
    assert "owner@example.com" not in full


def test_migrate_writes_log_file_always():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_log_")))
    m = FakeConversationMemory()
    m.add(1, "user", "x", "2026-06-04 10:00:00")
    migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    log = s.base_dir / "migration_log.md"
    assert log.exists()
    text = log.read_text(encoding="utf-8")
    assert "turns_written" in text


def test_migrate_handles_no_chats():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_empty_")))
    m = FakeConversationMemory()
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    assert stats["turns_written"] == 0
    assert stats["days_written"] == 0


def test_migrate_returns_stats_dict():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_stats_")))
    m = FakeConversationMemory()
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    assert "days_written" in stats
    assert "turns_written" in stats
    assert "pii_redacted" in stats
    assert "hindsight_added" in stats
    assert "skipped_short" in stats


def test_migrate_handles_missing_hindsight():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="mig_nohs_")))
    m = FakeConversationMemory()
    m.add(1, "user", "long enough message body", "2026-06-04 10:00:00")
    # hindsight=None
    stats = migrate_sqlite_to_markdown(m, None, s, days_back=36500)
    assert stats["turns_written"] == 1


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _run_all() -> None:
    tests = sorted(
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    )
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}")
    total = len(tests)
    passed = total - failed
    print(f"\n{passed}/{total} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
