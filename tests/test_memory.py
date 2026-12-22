"""
tests/test_memory.py — tests for memory.py.

Run:  python tests/test_memory.py

Covers:
  - get_last_user_activity returns 0.0 for unknown chat
  - add(user) bumps last_user_activity
  - add(assistant) does NOT bump
  - multiple add(user) keeps the latest
  - set_last_user_activity overrides
  - bad meta value doesn't crash get_last_user_activity
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# memory.py imports config (DATA_DIR, MEMORY_DIR, ...) so we point those
# at a tempdir BEFORE importing.
import os
_tmp = Path(tempfile.mkdtemp(prefix="mem_test_"))
os.environ["DATA_DIR"] = str(_tmp / "data")
os.environ["MEMORY_DIR"] = str(_tmp / "mem")
os.environ["BACKUP_DIR"] = str(_tmp / "backup")
os.environ["OLLAMA_URL"] = "http://localhost:0"
os.environ["MODEL"] = "test-model"
# memory.py tries to import from config; create a stub if real one fails
try:
    from core.config import DATA_DIR, MEMORY_DIR  # noqa: F401
except Exception:
    import types
    cfg = types.ModuleType("config")
    cfg.DATA_DIR = str(_tmp / "data")
    cfg.MEMORY_DIR = str(_tmp / "mem")
    cfg.OLLAMA_URL = "http://localhost:0"
    cfg.MODEL = "test-model"
    sys.modules["config"] = cfg

from core.conversation_memory import ConversationMemory


def _fresh_memory() -> ConversationMemory:
    """Build a ConversationMemory in an isolated tempdir so tests don't
    touch the real DB.

    ConversationMemory stores its DB_PATH as a *class attribute* evaluated
    at import time, so we can't just point MEMORY_DIR at a tmpdir — we
    have to patch the class attributes directly. Same for BACKUP_PATH.
    """
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="mem_test_"))
    test_db = tmp / "memory.db"
    test_backup = tmp / "memory_backup.db"
    ConversationMemory.DB_PATH = test_db
    ConversationMemory.BACKUP_PATH = test_backup
    return ConversationMemory()


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------

def test_get_last_user_activity_unknown_chat_returns_zero():
    m = _fresh_memory()
    assert m.get_last_user_activity(999999) == 0.0


def test_get_last_user_activity_handles_garbage_value():
    # If the meta table somehow ends up with a non-numeric value,
    # we want a clean 0.0, not a crash.
    m = _fresh_memory()
    m._meta_set(42, "last_user_activity", "not-a-number")
    assert m.get_last_user_activity(42) == 0.0


# ---------------------------------------------------------------------------
# add() bumps last_user_activity only for user role
# ---------------------------------------------------------------------------

def test_add_user_bumps_last_activity():
    m = _fresh_memory()
    chat = 1001
    assert m.get_last_user_activity(chat) == 0.0
    before = time.time()
    m.add(chat, "user", "hello there")
    after = time.time()
    ts = m.get_last_user_activity(chat)
    assert before <= ts <= after, f"ts {ts} not in [{before},{after}]"


def test_add_assistant_does_not_bump_activity():
    m = _fresh_memory()
    chat = 1002
    m.add(chat, "user", "first user turn")
    user_ts = m.get_last_user_activity(chat)
    assert user_ts > 0

    # wait a bit so any accidental bump would be visible
    time.sleep(0.05)
    m.add(chat, "assistant", "first assistant turn")
    assert m.get_last_user_activity(chat) == user_ts, (
        "assistant turn should not have moved last_user_activity"
    )


def test_add_multiple_users_keeps_latest():
    m = _fresh_memory()
    chat = 1003
    m.add(chat, "user", "first")
    first_ts = m.get_last_user_activity(chat)
    time.sleep(0.05)
    m.add(chat, "user", "second")
    second_ts = m.get_last_user_activity(chat)
    assert second_ts > first_ts
    assert m.get_last_user_activity(chat) == second_ts


# ---------------------------------------------------------------------------
# set_last_user_activity
# ---------------------------------------------------------------------------

def test_set_last_user_activity_overrides():
    m = _fresh_memory()
    chat = 1004
    m.set_last_user_activity(chat, 1700000000.5)
    assert m.get_last_user_activity(chat) == 1700000000.5


def test_set_last_user_activity_stringifies():
    # Internally the value is stored as a string in the meta table.
    # get_last_user_activity should still parse it back to a float.
    m = _fresh_memory()
    chat = 1005
    m._meta_set(chat, "last_user_activity", "1234567890.0")
    assert m.get_last_user_activity(chat) == 1234567890.0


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
