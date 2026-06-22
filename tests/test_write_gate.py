"""
tests/test_write_gate.py — tests for memory_layer/write_gate.py.

Run:  python tests/test_write_gate.py

Covers:
  - clean text writes immediately
  - PII text blocks the write and surfaces a /y /n message
  - PII text approved (y) writes a redacted version
  - PII text denied (n) discards
  - resolve() with no pending turn is a no-op
  - resolve() with non-yes/no input leaves the pending turn alone
  - second PII turn replaces the first (only one pending at a time)
  - pending_summary() returns "" when nothing is held
  - clean turn after pending one auto-discards the pending turn
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store
from memory_layer.write_gate import WriteGate


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fresh_gate(mode: str = "ask") -> tuple[WriteGate, Store]:
    # These tests exercise the legacy interactive flow, so default to
    # mode="ask". The live default is now "redact" (see _redact tests).
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="gate_test_")))
    g = WriteGate(s, session_id=1, mode=mode)
    return g, s


def test_redact_mode_is_default_and_silent():
    """Default mode auto-redacts PII and writes silently — no prompt."""
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="gate_redact_")))
    g = WriteGate(s, session_id=1)  # no mode → env default 'redact'
    # (guard against an env override in the test environment)
    g.mode = "redact"
    blocked, msg = g.offer("ping me at owner@example.com about it", "ok")
    assert blocked is False
    assert msg == ""
    assert not g.has_pending
    entries = list(s.iter_entries())
    assert len(entries) == 2  # written, not held
    day_text = s.read_day(entries[0].day)
    assert "owner@example.com" not in day_text  # redacted
    assert "<email" in day_text


def test_drop_mode_writes_nothing_silently():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="gate_drop_")))
    g = WriteGate(s, session_id=1, mode="drop")
    blocked, msg = g.offer("call 415-555-1234 now", "ok")
    assert blocked is False
    assert msg == ""
    assert list(s.iter_entries()) == []  # nothing written


# ---------------------------------------------------------------------------
# clean path
# ---------------------------------------------------------------------------

def test_clean_text_writes_immediately():
    g, s = _fresh_gate()
    blocked, msg = g.offer("let's talk about the deploy tomorrow", "ok, will do")
    assert blocked is False
    assert msg == ""
    # both user and assistant turns are in the store
    entries = list(s.iter_entries())
    assert len(entries) == 2
    assert entries[0].role == "user"
    assert entries[1].role == "assistant"
    assert entries[0].preview  # non-empty


# ---------------------------------------------------------------------------
# blocked path
# ---------------------------------------------------------------------------

def test_pii_text_blocks_and_offers():
    g, s = _fresh_gate()
    blocked, msg = g.offer(
        "ping me at owner@example.com about the deploy",
        "ok, will do",
    )
    assert blocked is True
    assert msg
    assert "yes" in msg.lower() and "no" in msg.lower()
    # the store should have NOTHING — the turn is held back
    assert list(s.iter_entries()) == []
    assert g.has_pending


def test_pii_text_approved_writes_redacted():
    g, s = _fresh_gate()
    g.offer("ping me at owner@example.com about the deploy", "ok")
    assert g.has_pending
    # user replies "yes"
    consumed = g.resolve("yes")
    assert consumed is True
    assert not g.has_pending
    # now the store has both turns; the email is gone from the user text
    entries = list(s.iter_entries())
    assert len(entries) == 2
    user_text_in_file = s.read_day(entries[0].day)
    assert "owner@example.com" not in user_text_in_file
    # the redacted marker should be present
    assert "<email" in user_text_in_file


def test_pii_text_approved_case_insensitive():
    g, s = _fresh_gate()
    g.offer("call 415-555-1234 about it", "ok")
    assert g.resolve("YES") is True
    assert not g.has_pending
    assert len(list(s.iter_entries())) == 2


# ---------------------------------------------------------------------------
# deny path
# ---------------------------------------------------------------------------

def test_pii_text_denied_discards():
    g, s = _fresh_gate()
    g.offer("ping me at owner@example.com about the deploy", "ok")
    assert g.has_pending
    consumed = g.resolve("no")
    assert consumed is True
    assert not g.has_pending
    # nothing got written
    assert list(s.iter_entries()) == []


def test_pii_text_denied_with_exclamation():
    g, s = _fresh_gate()
    g.offer("ping me at owner@example.com about the deploy", "ok")
    assert g.resolve("no!") is True
    assert not g.has_pending


# ---------------------------------------------------------------------------
# no pending
# ---------------------------------------------------------------------------

def test_no_pending_does_nothing():
    g, _s = _fresh_gate()
    consumed = g.resolve("yes")
    assert consumed is False
    assert g.resolve("") is False
    assert g.resolve("any old text") is False


def test_pii_with_yes_inside_clean_turn_ignored():
    # "yes" inside a longer text is not a yes/no reply — it should
    # not auto-resolve the pending turn.
    g, s = _fresh_gate()
    g.offer("ping me at owner@example.com about the deploy", "ok")
    assert g.has_pending
    consumed = g.resolve("oh yes that reminds me, let's also talk about...")
    assert consumed is False
    # the pending turn is still held
    assert g.has_pending


# ---------------------------------------------------------------------------
# second PII turn replaces first
# ---------------------------------------------------------------------------

def test_second_pii_turn_replaces_first():
    g, s = _fresh_gate()
    g.offer("first: owner@example.com", "ok")
    g.offer("second: 415-555-1234", "ok again")
    # the first one was replaced — only one pending
    assert g.has_pending
    # resolve the second; only the second is written
    assert g.resolve("yes") is True
    entries = list(s.iter_entries())
    assert len(entries) == 2
    # the first one (with the email) was discarded
    full = s.read_day(entries[0].day)
    assert "owner@example.com" not in full
    # the second (with the phone) is now redacted
    assert "<phone" in full or "415-555-1234" not in full


# ---------------------------------------------------------------------------
# clean turn after pending auto-discards
# ---------------------------------------------------------------------------

def test_clean_turn_after_pending_discards_old():
    g, s = _fresh_gate()
    g.offer("first: owner@example.com", "ok")
    assert g.has_pending
    # user follows up with a clean message — the old pending turn is
    # dropped, the new one is written
    blocked, msg = g.offer("let's talk about something else", "ok")
    assert blocked is False
    assert not g.has_pending
    # the store has the second (clean) turn, not the first
    entries = list(s.iter_entries())
    assert len(entries) == 2
    full = s.read_day(entries[0].day)
    assert "owner@example.com" not in full
    assert "let's talk about something else" in full


# ---------------------------------------------------------------------------
# pending_summary
# ---------------------------------------------------------------------------

def test_pending_summary_empty_when_nothing_held():
    g, _s = _fresh_gate()
    assert g.pending_summary() == ""


def test_pending_summary_contains_day_and_role():
    g, _s = _fresh_gate()
    g.offer("ping me at owner@example.com", "ok")
    summary = g.pending_summary()
    assert "user" in summary
    assert "PII" in summary
    assert "1 span" in summary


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
