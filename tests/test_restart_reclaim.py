"""tests/test_restart_reclaim.py — work a restart killed is reported, not dropped.

A delegation is an asyncio task, so it dies with the process. Before this,
that was silent: the task vanished, nothing called mark_done, and Owner was
left waiting on a result that could never arrive. snapshot() already stopped
SHOWING the ghost as active (2026-08-05), which fixed the spinner but not
the loss.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.agent_status as A  # noqa: E402

DEAD_PID = 999999


def _isolate(tmp):
    """Point the module's JSON at a temp dir."""
    A._path = lambda: os.path.join(tmp, "agent_status.json")


def _fresh():
    tmp = tempfile.mkdtemp()
    _isolate(tmp)
    return tmp


def _force_pid(agent, chat_id, pid):
    data = A._read()
    data["active"][A._key(agent, chat_id)]["pid"] = pid
    A._write(data)


# ── the core behaviour ─────────────────────────────────────────────────────

def test_a_dead_owner_is_reclaimed():
    _fresh()
    A.mark_start("coder", "download 8 chapters", chat_id=123456789, pet="Rhea")
    _force_pid("coder", 123456789, DEAD_PID)
    orphans = A.reclaim_orphans()
    assert len(orphans) == 1
    assert orphans[0]["pet"] == "Rhea"
    assert orphans[0]["status"] == "interrupted"
    assert A.snapshot()["active"] == []


def test_a_live_owner_is_left_alone():
    """zara-server and discord_bot share this file — stealing a peer's
    running job would be worse than the ghost we're clearing."""
    _fresh()
    A.mark_start("researcher", "find 3 anime", chat_id=1, pet="Zoya")
    assert A.reclaim_orphans() == []            # our own pid, still alive
    assert len(A.snapshot()["active"]) == 1


def test_reclaim_is_idempotent():
    """A second startup must not re-report the same loss."""
    _fresh()
    A.mark_start("coder", "t", chat_id=1, pet="Rhea")
    _force_pid("coder", 1, DEAD_PID)
    assert len(A.reclaim_orphans()) == 1
    assert A.reclaim_orphans() == []


def test_orphan_lands_in_recent_so_it_is_auditable():
    _fresh()
    A.mark_start("coder", "t", chat_id=1, pet="Rhea")
    _force_pid("coder", 1, DEAD_PID)
    A.reclaim_orphans()
    rec = A.snapshot()["recent"]
    assert rec and rec[0]["status"] == "interrupted"
    assert "never finished" in rec[0]["summary"]


def test_pre_pid_entries_fall_back_to_the_staleness_window():
    """Entries written before pids existed must not be judged by a pid."""
    _fresh()
    A.mark_start("coder", "t", chat_id=1, pet="Rhea")
    data = A._read()
    key = A._key("coder", 1)
    del data["active"][key]["pid"]
    A._write(data)
    assert A.reclaim_orphans() == []             # recent -> assume alive
    data = A._read()
    data["active"][key]["started_at"] -= (A._STALE_AFTER_S + 60)
    A._write(data)
    assert len(A.reclaim_orphans()) == 1         # old -> lost


def test_a_finished_run_is_never_reclaimed():
    _fresh()
    A.mark_start("coder", "t", chat_id=1, pet="Rhea")
    A.mark_done("coder", chat_id=1, status="success", summary="did it")
    assert A.reclaim_orphans() == []


def test_multiple_orphans_newest_first():
    _fresh()
    for i, name in enumerate(("coder", "researcher", "recruiter")):
        A.mark_start(name, f"task {i}", chat_id=i, pet=name.title())
        _force_pid(name, i, DEAD_PID)
    orphans = A.reclaim_orphans()
    assert len(orphans) == 3
    ts = [r["started_at"] for r in orphans]
    assert ts == sorted(ts, reverse=True)


def test_reclaim_never_raises_on_a_corrupt_file():
    tmp = _fresh()
    Path(tmp, "agent_status.json").write_text("{not json")
    assert A.reclaim_orphans() == []


# ── the message ────────────────────────────────────────────────────────────

def test_no_message_when_nothing_was_lost():
    assert A.describe_orphans([]) == ""


def test_message_names_who_and_what():
    _fresh()
    A.mark_start("coder", "Download all 8 chapters of Taoreta Fujin",
                 chat_id=123456789, pet="Rhea")
    _force_pid("coder", 123456789, DEAD_PID)
    msg = A.describe_orphans(A.reclaim_orphans())
    assert "Rhea" in msg
    assert "Taoreta" in msg
    assert "restart" in msg.lower()
    assert msg.strip().endswith("?")          # it offers to re-run


def test_message_is_singular_or_plural():
    one = A.describe_orphans([{"pet": "Rhea", "task": "x"}])
    many = A.describe_orphans([{"pet": "Rhea", "task": "x"},
                               {"pet": "Zoya", "task": "y"}])
    assert "ek kaam" in one and "2 kaam" in many


def test_message_caps_the_list():
    rows = [{"pet": f"A{i}", "task": f"t{i}"} for i in range(9)]
    msg = A.describe_orphans(rows)
    assert "aur 4 aur" in msg
    assert msg.count("•") == 5


def test_message_survives_missing_fields():
    assert A.describe_orphans([{}])            # must not raise


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
