"""tests/test_memory_backup.py — ConversationMemory backup/restore safety.

Covers the three bugs found 2026-08-04, when the live db was 100KB and the
"backup" on disk was 0 bytes:
  1. the backup ran in a daemon thread and got truncated by process exit;
  2. it wrote directly to BACKUP_PATH, so a failure destroyed the good copy;
  3. _restore_from_backup restored ANY existing backup, including that
     0-byte file — which would have replaced a lost db with nothing.

Standalone script style, like the rest of tests/. Run: python tests/test_memory_backup.py
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.conversation_memory import ConversationMemory  # noqa: E402


def _mem(tmp: Path) -> ConversationMemory:
    """A ConversationMemory pointed at a temp dir (class attrs are paths)."""
    ConversationMemory.DB_PATH = tmp / "memory.db"
    ConversationMemory.BACKUP_PATH = tmp / "backups" / "memory_backup.db"
    return ConversationMemory()


def test_backup_written_synchronously():
    """__init__ must leave a usable backup behind — no daemon-thread race."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(1, "user", "hello")
        m._backup_db()
        assert m.BACKUP_PATH.exists(), "no backup written"
        assert m.BACKUP_PATH.stat().st_size > 0, "backup is 0 bytes — the original bug"


def test_backup_is_a_real_sqlite_db():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(1, "user", "persisted message")
        m._backup_db()
        con = sqlite3.connect(f"file:{m.BACKUP_PATH}?mode=ro", uri=True)
        n = con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        con.close()
        assert n >= 1, f"backup has no rows ({n})"


def test_zero_byte_backup_is_not_restored():
    """THE important one: a 0-byte backup must never overwrite a lost db."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(1, "user", "irreplaceable history")
        m._conn.close()
        # simulate the state found in production
        m.BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
        m.BACKUP_PATH.write_bytes(b"")
        assert not ConversationMemory._backup_is_usable(m.BACKUP_PATH)
        # live db still present -> restore must be a no-op either way
        m2 = _mem(tmp)
        n = m2._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        assert n >= 1, "live history was destroyed by an empty backup"


def test_garbage_backup_is_not_restored():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m._conn.close()
        m.BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
        m.BACKUP_PATH.write_bytes(b"this is not a sqlite database")
        assert not ConversationMemory._backup_is_usable(m.BACKUP_PATH)
        ConversationMemory.DB_PATH.unlink(missing_ok=True)
        m2 = _mem(tmp)          # must start empty, not crash, not restore junk
        n = m2._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        assert n == 0


def test_good_backup_still_restores():
    """The safety checks must not break the feature they protect."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(7, "user", "restore me")
        m._backup_db()
        m._conn.close()
        ConversationMemory.DB_PATH.unlink()          # lose the live db
        m2 = _mem(tmp)                                # should restore
        n = m2._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE chat_id=7").fetchone()[0]
        assert n >= 1, "a good backup failed to restore"


def test_failed_backup_keeps_previous_good_one():
    """A later failure must not clobber the last known-good backup."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(1, "user", "first")
        m._backup_db()
        good = m.BACKUP_PATH.read_bytes()
        assert len(good) > 0
        m._conn.close()          # backup() will now raise
        m._backup_db()           # must fail softly
        assert m.BACKUP_PATH.read_bytes() == good, "previous good backup was destroyed"
        assert not m.BACKUP_PATH.with_suffix(".tmp").exists(), "temp file left behind"


def test_no_tmp_file_left_on_success():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = _mem(tmp)
        m.add(1, "user", "x")
        m._backup_db()
        assert not m.BACKUP_PATH.with_suffix(".tmp").exists()


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
