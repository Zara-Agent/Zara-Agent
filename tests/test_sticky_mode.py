"""tests/test_sticky_mode.py — task mode survives vague follow-ups.

"ok so what would you change?" used to drop straight back to chat mid-
investigation (seen live 2026-08-05), taking the full toolset away exactly
when it was still being used. Task mode is now sticky for TASK_STICKY_TURNS
follow-ups, and a clearly casual line ends the streak at once.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.gateway import _classify_turn_mode, TASK_STICKY_TURNS  # noqa: E402
from gateway.session import Session  # noqa: E402


def _s():
    return Session(chat_id=1)


def test_work_turn_enters_task():
    s = _s()
    assert _classify_turn_mode("why is the archive failing?", s) == "task"
    assert s.task_sticky == TASK_STICKY_TURNS


def test_vague_followup_stays_task():
    """The bug: this dropped to chat mid-investigation."""
    s = _s()
    _classify_turn_mode("why is the archive failing?", s)
    assert _classify_turn_mode("ok so what would you change?", s) == "task"
    assert _classify_turn_mode("why?", s) == "task"


def test_stickiness_decays():
    s = _s()
    _classify_turn_mode("fix the parser", s)
    for _ in range(TASK_STICKY_TURNS):
        assert _classify_turn_mode("and then?", s) == "task"
    # budget spent -> back to chat
    assert _classify_turn_mode("and then?", s) == "chat"


def test_casual_line_breaks_the_streak():
    s = _s()
    _classify_turn_mode("debug the memory archive", s)
    assert s.task_sticky > 0
    assert _classify_turn_mode("thanks!", s) == "chat"
    assert s.task_sticky == 0


def test_casual_prefix_does_not_break_a_real_question():
    """'thanks, now why is it still failing?' is NOT a casual turn."""
    s = _s()
    _classify_turn_mode("debug the memory archive", s)
    assert _classify_turn_mode("thanks, now why is it still failing?", s) == "task"


def test_hinglish_casual_breaks_streak():
    s = _s()
    _classify_turn_mode("fix the parser", s)
    assert _classify_turn_mode("accha", s) == "chat"


def test_plain_chat_never_becomes_task():
    s = _s()
    for msg in ("hey", "kaise ho", "haha nice", "recommend me an anime"):
        assert _classify_turn_mode(msg, s) == "chat", msg


def test_new_work_turn_refreshes_budget():
    s = _s()
    _classify_turn_mode("fix the parser", s)
    _classify_turn_mode("and then?", s)          # spends one
    _classify_turn_mode("now debug the archive", s)  # real work again
    assert s.task_sticky == TASK_STICKY_TURNS


def test_pinned_task_ignores_everything():
    s = _s()
    s.mode = "task"
    assert _classify_turn_mode("thanks!", s) == "task"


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
