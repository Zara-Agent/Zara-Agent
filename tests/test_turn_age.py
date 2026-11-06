#!/usr/bin/env python3
"""Tests for timestamp-aware rehydration.

Pins the fix for the 2026-08-16 bug where a 3-day-old turn was replayed to
the model as current: she answered "a chat message" from a stale
"a chat message" while her own system prompt carried the correct time, and
parroted that turn's wording verbatim.
"""
import time

import pytest

from gateway.session import Session
from gateway.agent_loop import _with_age, _humanise_age


# --- rehydrate carries timestamps -----------------------------------------

def test_rehydrate_accepts_pairs_for_back_compat():
    s = Session(chat_id=1)
    n = s.rehydrate([("user", "hi"), ("assistant", "hey")])
    assert n == 1
    t = s.recent_turns()[0]
    assert t.user_text == "hi" and t.assistant_text == "hey"
    assert t.user_ts == 0.0          # unknown age, not "now"


def test_rehydrate_carries_real_timestamps():
    ts = time.time() - 86400
    s = Session(chat_id=1)
    s.rehydrate([("user", "hi", ts), ("assistant", "hey", ts)])
    t = s.recent_turns()[0]
    assert t.user_ts == pytest.approx(ts)
    assert t.assistant_ts == pytest.approx(ts)


def test_rehydrate_handles_orphan_assistant_turn():
    ts = time.time() - 3600
    s = Session(chat_id=1)
    n = s.rehydrate([("assistant", "solo", ts)])
    assert n == 1
    assert s.recent_turns()[0].assistant_ts == pytest.approx(ts)


def test_rehydrate_skips_empty_content():
    s = Session(chat_id=1)
    assert s.rehydrate([("user", "", 123.0)]) == 0


# --- age rendering ---------------------------------------------------------

def test_fresh_turn_is_not_marked():
    """Live conversation must render exactly as before the fix."""
    txt = "haan babu"
    assert _with_age(txt, time.time() - 60) == txt


def test_stale_turn_is_marked_with_age():
    out = _with_age("4 baj rahe hain", time.time() - 3 * 86400)
    assert out.startswith("[")
    assert "3 days ago" in out
    assert out.endswith("4 baj rahe hain")


def test_unknown_timestamp_is_left_alone():
    """ts==0 means age unknown; guessing would reintroduce the bug."""
    assert _with_age("hi", 0.0) == "hi"


def test_kill_switch_disables_marking(monkeypatch):
    monkeypatch.setenv("ZARA_TURN_TIMESTAMPS", "0")
    txt = "old thing"
    assert _with_age(txt, time.time() - 5 * 86400) == txt


def test_stale_threshold_is_configurable(monkeypatch):
    monkeypatch.setenv("ZARA_TURN_STALE_SECS", "10")
    monkeypatch.setenv("ZARA_STAMP_SAME_DAY", "1")  # threshold test; same-day stamps are off by default
    out = _with_age("x", time.time() - 60)
    assert out != "x"


def test_humanise_age_buckets():
    assert _humanise_age(120) == "2 min ago"
    assert _humanise_age(4 * 3600) == "4h ago"
    assert _humanise_age(3 * 86400) == "3 days ago"


def test_marked_text_preserves_original_content():
    """The model must still see the exact original wording."""
    original = "tu abhi tak jaaga hai? headache theek hua?"
    out = _with_age(original, time.time() - 4 * 86400)
    assert original in out
