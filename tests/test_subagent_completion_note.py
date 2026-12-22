"""test_subagent_completion_note.py — prove the "still searching" fix.

The bug: a sub-agent completion is saved to the store + delivered to Owner,
but never enters the live Session buffer, so the orchestrator's history
window (session.recent_turns()) only sees "Started <agent>... running" and
reports the finished task as still in progress.

These tests prove the fix mechanism: Session.note_assistant injects an
assistant-only turn into the deque, and a warm session that previously held
only the "Started..." turn now also holds the completion note — so the next
turn's history window sees DONE, not still-running.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gateway.session import Session, BufferedTurn


def test_note_assistant_appends_assistant_only_turn():
    s = Session(chat_id=1)
    s.note_assistant("[Zoya (researcher) finished — DONE. Do NOT report as still running.]")
    turns = s.recent_turns()
    assert len(turns) == 1
    t = turns[0]
    assert t.user_text == ""          # no matching user message
    assert "DONE" in t.assistant_text
    assert "still running" in t.assistant_text


def test_note_assistant_empty_is_noop():
    s = Session(chat_id=1)
    s.note_assistant("")
    assert len(s.recent_turns()) == 0


def test_completion_note_visible_after_started_turn():
    """The exact bug scenario: a warm session holds the 'Started Zoya...
    running' live turn. After the fix, the completion note is injected and
    appears in recent_turns() — so the next turn's history window (which
    reads recent_turns()[:-1]) sees DONE, not just 'running'."""
    s = Session(chat_id=1)
    # the live turn when Zoya was spawned (user asked, Zara said "started")
    s.begin_turn("find me lcd prices")
    s.last_turn().assistant_text = (
        "Started Zoya (researcher) on it in the background. "
        "The result will be delivered when it's done — she's running now.")
    # background job finishes -> completion note injected
    s.note_assistant(
        "[Zoya (researcher) finished the delegated task — DONE. "
        "The full result was delivered to Owner in this chat. "
        "Do NOT report Zoya as still running, searching, or in progress; "
        "the task is complete. Outcome: found listings but no live prices.]")
    # now a new user turn arrives ("hi")
    s.begin_turn("hi")
    history = s.recent_turns()[:-1]  # what the orchestrator feeds the model
    # the completion note is in the window
    assert any("DONE" in (t.assistant_text or "") for t in history), \
        "completion note missing from history window"
    assert any("still running" in (t.assistant_text or "") for t in history)
    # the old 'running now' turn is still there too, but the DONE note is NEWER
    last_asst = [t for t in history if t.assistant_text][-1]
    assert "DONE" in last_asst.assistant_text, \
        "DONE note should be the most recent assistant turn before 'hi'"


def test_deque_maxlen_still_trims():
    """note_assistant must not break the deque cap."""
    s = Session(chat_id=1, max_turns=3)
    for i in range(6):
        s.note_assistant(f"note {i}")
    assert len(s.recent_turns()) == 3
    texts = [t.assistant_text for t in s.recent_turns()]
    assert texts == ["note 3", "note 4", "note 5"]


if __name__ == "__main__":
    test_note_assistant_appends_assistant_only_turn()
    test_note_assistant_empty_is_noop()
    test_completion_note_visible_after_started_turn()
    test_deque_maxlen_still_trims()
    print("ALL 4 subagent-completion-note tests PASS")