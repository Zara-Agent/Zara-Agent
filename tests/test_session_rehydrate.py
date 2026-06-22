"""Session.rehydrate + Store.recent_turn_pairs: after a restart the
conversation buffer is pre-filled from the markdown store so Zara keeps
the live thread instead of resetting to a cold default voice.

Standalone test (repo convention — no pytest framework)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.session import Session
from memory_layer.store import Store


def test_rehydrate_folds_user_assistant_pairs():
    s = Session(chat_id=1)
    added = s.rehydrate([
        ("user", "what's the plan for the reel feature"),
        ("assistant", "download first, then confirm before i explain"),
        ("user", "yeah exactly"),
        ("assistant", "got it — i'll wire that up"),
    ])
    assert added == 2, added
    turns = s.recent_turns()
    assert len(turns) == 2, turns
    assert turns[0].user_text == "what's the plan for the reel feature"
    assert turns[0].assistant_text == "download first, then confirm before i explain"
    assert turns[1].user_text == "yeah exactly"
    assert turns[1].assistant_text == "got it — i'll wire that up"


def test_rehydrate_handles_consecutive_user_messages():
    s = Session(chat_id=2)
    s.rehydrate([
        ("user", "hey"),
        ("user", "you there?"),
        ("assistant", "yep, here"),
    ])
    turns = s.recent_turns()
    # first user message stays unanswered (its own turn); the second
    # user message gets the assistant reply
    assert len(turns) == 2, turns
    assert turns[0].user_text == "hey" and turns[0].assistant_text == ""
    assert turns[1].user_text == "you there?"
    assert turns[1].assistant_text == "yep, here"


def test_rehydrate_handles_leading_assistant():
    s = Session(chat_id=3)
    s.rehydrate([
        ("assistant", "morning! how'd you sleep"),
        ("user", "fine thanks"),
    ])
    turns = s.recent_turns()
    assert len(turns) == 2, turns
    assert turns[0].user_text == "" and turns[0].assistant_text == "morning! how'd you sleep"
    assert turns[1].user_text == "fine thanks"


def test_rehydrate_respects_buffer_maxlen():
    s = Session(chat_id=4, max_turns=3)
    pairs = []
    for i in range(10):
        pairs.append(("user", f"msg {i}"))
        pairs.append(("assistant", f"reply {i}"))
    s.rehydrate(pairs)
    turns = s.recent_turns()
    assert len(turns) == 3, len(turns)
    # newest survive
    assert turns[-1].user_text == "msg 9"


def test_rehydrate_skips_empty_content():
    s = Session(chat_id=5)
    added = s.rehydrate([("user", ""), ("assistant", "")])
    assert added == 0, added
    assert s.recent_turns() == []


def test_store_recent_turn_pairs_roundtrips():
    tmp = tempfile.mkdtemp(prefix="rehyd_")
    store = Store(base_dir=Path(tmp))
    from datetime import date
    day = date.today().isoformat()
    store.append_turn(day, "2026-06-13T10:00:00", "user", "are the agents working now")
    store.append_turn(day, "2026-06-13T10:00:05", "assistant", "yeah sia and myra are green")
    pairs = store.recent_turn_pairs(max_days=2, limit=12)
    assert ("user", "are the agents working now") in pairs, pairs
    assert ("assistant", "yeah sia and myra are green") in pairs, pairs
    # and it folds cleanly into a session
    s = Session(chat_id=6)
    s.rehydrate(pairs)
    assert any("agents working" in t.user_text for t in s.recent_turns())


def test_store_recent_turn_pairs_skips_tool_junk_and_proactive():
    tmp = tempfile.mkdtemp(prefix="rehyd2_")
    store = Store(base_dir=Path(tmp))
    from datetime import date
    day = date.today().isoformat()
    store.append_turn(day, "2026-06-13T11:00:00", "user", "ok")
    store.append_turn(day, "2026-06-13T11:00:01", "assistant", '{"ok": true, "data": 1}')
    store.append_turn(day, "2026-06-13T11:00:02", "assistant", "[Proactive] just checking in")
    store.append_turn(day, "2026-06-13T11:00:03", "assistant", "real reply here")
    pairs = store.recent_turn_pairs(max_days=2, limit=12)
    contents = [c for _, c in pairs]
    assert "real reply here" in contents, pairs
    assert not any(c.startswith("[Proactive]") for c in contents), pairs
    assert not any(c.startswith('{"ok"') for c in contents), pairs


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                print(f"FAIL {name}: {e}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
