"""tests/test_agent_status.py — cross-process agent status for the PWA.

The bot and zara-server are separate processes, so the PWA cannot see
Gateway._agent_inflight. This file is the shared surface; these tests pin the
behaviour the UI depends on, especially that a bot restart mid-delegation
cannot leave a spinner running forever.
"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import agent_status as st  # noqa: E402


def _isolate():
    d = tempfile.mkdtemp()
    st._path = lambda: str(Path(d) / "agent_status.json")
    return d


def test_start_shows_as_active():
    _isolate()
    st.mark_start("coder", "fix the parser", chat_id=1, pet="Rhea")
    snap = st.snapshot()
    assert snap["busy"] is True
    assert snap["active"][0]["agent"] == "coder"
    assert snap["active"][0]["pet"] == "Rhea"


def test_done_moves_to_recent():
    _isolate()
    st.mark_start("coder", "t", chat_id=1)
    st.mark_done("coder", chat_id=1, status="success", summary="all tests pass")
    snap = st.snapshot()
    assert snap["busy"] is False and snap["active"] == []
    assert snap["recent"][0]["status"] == "success"
    assert snap["recent"][0]["duration_s"] is not None


def test_two_agents_tracked_independently():
    _isolate()
    st.mark_start("coder", "a", chat_id=1)
    st.mark_start("reasoner", "b", chat_id=1)
    assert len(st.snapshot()["active"]) == 2
    st.mark_done("coder", chat_id=1)
    snap = st.snapshot()
    assert [a["agent"] for a in snap["active"]] == ["reasoner"]


def test_same_agent_different_chats():
    _isolate()
    st.mark_start("coder", "a", chat_id=1)
    st.mark_start("coder", "b", chat_id=2)
    assert len(st.snapshot()["active"]) == 2


def test_stale_entry_is_not_reported_active():
    """A bot restart mid-run must not leave a spinner going forever."""
    _isolate()
    st.mark_start("coder", "orphaned by a restart", chat_id=1)
    data = st._read()
    for v in data["active"].values():
        v["started_at"] = time.time() - (st._STALE_AFTER_S + 60)
    st._write(data)
    snap = st.snapshot()
    assert snap["active"] == [], snap
    assert len(snap["stale"]) == 1
    assert snap["busy"] is False


def test_clear_stale_removes_them():
    _isolate()
    st.mark_start("coder", "x", chat_id=1)
    data = st._read()
    for v in data["active"].values():
        v["started_at"] = time.time() - (st._STALE_AFTER_S + 60)
    st._write(data)
    assert st.clear_stale() == 1
    assert st.snapshot()["stale"] == []


def test_recent_is_capped():
    _isolate()
    for i in range(st._KEEP_RECENT + 6):
        st.mark_start("coder", f"t{i}", chat_id=i)
        st.mark_done("coder", chat_id=i)
    assert len(st.snapshot()["recent"]) == st._KEEP_RECENT


def test_done_without_start_does_not_crash():
    _isolate()
    st.mark_done("ghost", chat_id=99, status="error")
    assert st.snapshot()["recent"][0]["agent"] == "ghost"


def test_corrupt_file_does_not_crash():
    d = _isolate()
    Path(d, "agent_status.json").write_text("{ this is not json")
    assert st.snapshot() == {"active": [], "stale": [], "recent": [], "busy": False}
    st.mark_start("coder", "x", chat_id=1)      # still writable afterwards
    assert st.snapshot()["busy"] is True


def test_no_tmp_file_left_behind():
    d = _isolate()
    st.mark_start("coder", "x", chat_id=1)
    assert not Path(d, "agent_status.json.tmp").exists()


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
