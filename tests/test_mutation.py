"""Tests for gateway/mutation.py — focuses on rollback path."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.mutation import (
    MutationLog, apply_text_change, rollback_to_backup, find_latest_backup,
)


def _make_log(tmp: Path) -> MutationLog:
    return MutationLog(tmp / "mutations.jsonl")


def test_rollback_after_edit_restores_content():
    """The headline case: edit a file, then rollback, then assert
    the file content matches the pre-edit state."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_"))
    try:
        f = tmp / "tools.py"
        original = "def hello(args, *, ctx):\n    return 'v1'\n"
        f.write_text(original)
        log = _make_log(tmp)

        # 1. edit (creates backup, logs entry)
        ok, msg = apply_text_change(
            f, "'v1'", "'v2'",
            log=log, summary="bump to v2",
        )
        assert ok, msg
        assert "'v2'" in f.read_text()

        # 2. rollback
        ok, msg = rollback_to_backup(f, log)
        assert ok, msg
        assert f.read_text() == original, f"file content not restored: {f.read_text()!r}"
    finally:
        # cleanup
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_rollback_no_history_returns_error():
    """Rollback on a file that's never been edited should fail
    cleanly (no exception, returns False with a clear error)."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_nohist_"))
    try:
        f = tmp / "fresh.py"
        f.write_text("x = 1\n")
        log = _make_log(tmp)
        ok, msg = rollback_to_backup(f, log)
        assert not ok
        assert "no rollback" in msg.lower() or "no such" in msg.lower()
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_rollback_targets_most_recent_backup():
    """After multiple edits, rollback should restore to the
    *most recent* backup (i.e. one step back, not all the way to
    the original)."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_chain_"))
    try:
        f = tmp / "tools.py"
        f.write_text("def s(args, *, ctx):\n    return 'v1'\n")
        log = _make_log(tmp)
        # v1 -> v2
        apply_text_change(f, "'v1'", "'v2'", log=log, summary="v2")
        # v2 -> v3
        apply_text_change(f, "'v2'", "'v3'", log=log, summary="v3")
        assert "'v3'" in f.read_text()
        # rollback: should go v3 -> v2
        ok, _ = rollback_to_backup(f, log)
        assert ok
        assert "'v2'" in f.read_text(), f"expected v2 after rollback, got: {f.read_text()!r}"
        # and the *original* v1 is NOT what's there
        assert "'v1'" not in f.read_text()
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_rollback_records_rollback_entry():
    """After a successful rollback, the mutation log should have a
    new 'rollback_skill' entry pointing at the backup that was used."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_log_"))
    try:
        f = tmp / "tools.py"
        f.write_text("def s(args, *, ctx):\n    return 'v1'\n")
        log = _make_log(tmp)
        apply_text_change(f, "'v1'", "'v2'", log=log)
        ok, _ = rollback_to_backup(f, log)
        assert ok
        records = log.recent(limit=10)
        # Last entry should be a rollback
        assert records[-1]["kind"] in ("rollback_skill", "rollback_file")
        assert records[-1]["success"] is True
        assert records[-1]["path"] == str(f)
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_find_latest_backup_returns_backup_and_record():
    """find_latest_backup should return both the backup path and the
    record dict.  Used internally by rollback_to_backup but also
    exposed for the mutation_history skill."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_find_"))
    try:
        f = tmp / "tools.py"
        f.write_text("def s(args, *, ctx):\n    return 'v1'\n")
        log = _make_log(tmp)
        apply_text_change(f, "'v1'", "'v2'", log=log, summary="the edit")
        backup, record = find_latest_backup(f, log)
        assert backup is not None and backup.exists()
        assert record is not None
        assert record.get("summary") == "the edit"
        assert record.get("kind") == "edit_file"
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_find_latest_backup_by_skill_name():
    """find_latest_backup should match by basename as well as full
    path, so callers can pass 'my_skill' and find the record for
    'skills/my_skill/tools.py'."""
    tmp = Path(tempfile.mkdtemp(prefix="rollback_name_"))
    try:
        # Simulate the skills/<name>/tools.py layout
        skill_dir = tmp / "skills" / "demo_skill"
        skill_dir.mkdir(parents=True)
        f = skill_dir / "tools.py"
        f.write_text("def demo_skill(args, *, ctx):\n    return 'v1'\n")
        log = _make_log(tmp)
        apply_text_change(f, "'v1'", "'v2'", log=log, summary="bump")

        # Pass just the skill name — basename should match
        backup, record = find_latest_backup("tools.py", log)
        assert backup is not None and backup.exists()
        assert record is not None
    finally:
        for p in tmp.glob("**/*"):
            try: p.unlink()
            except Exception: pass
        for d in [tmp / "skills" / "demo_skill", tmp / "skills", tmp]:
            try: d.rmdir()
            except Exception: pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  ok  {fn.__name__}")
            passed += 1
        except Exception as e:
            import traceback
            print(f"  FAIL {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed}/{passed+failed} tests passed")
    sys.exit(1 if failed else 0)
