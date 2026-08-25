"""gateway.outcomes — the structured outcome bus the healer will consume.

Step 1 of the zara-healer rollout: emit only, zero behaviour change.

The emitter sits in a live hot path (every turn, every sub-agent run), so the
properties that matter are not "does it write JSON" but "can it ever hurt the
bot". Most of this file is about that: it must not raise, must not block on a
full disk, must not grow without bound, and must not become a second
unmanaged copy of Owner's conversation.
"""
import importlib
import json
import os

import pytest


@pytest.fixture
def outcomes(tmp_path, monkeypatch):
    """A fresh module bound to a temp bus."""
    monkeypatch.setenv("ZARA_OUTCOMES_PATH", str(tmp_path / "bus.jsonl"))
    monkeypatch.setenv("ZARA_OUTCOMES", "1")
    monkeypatch.delenv("ZARA_OUTCOMES_MAX_BYTES", raising=False)
    import gateway.outcomes as o
    importlib.reload(o)
    return o


def _lines(o):
    p = o.bus_path()
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ── it records what the healer needs ──────────────────────────────────────
def test_emit_writes_one_json_line_per_call(outcomes):
    outcomes.emit("turn_done", chat_id=55, rounds=1, tools=0)
    outcomes.emit("turn_done", chat_id=55, rounds=2, tools=3)
    rows = _lines(outcomes)
    assert len(rows) == 2
    assert rows[0]["kind"] == "turn_done" and rows[0]["tools"] == 0
    assert rows[1]["tools"] == 3


def test_every_record_is_timestamped(outcomes):
    outcomes.emit("turn_done", tools=0)
    assert _lines(outcomes)[0]["ts"]


def test_none_fields_are_dropped_not_stored_as_null(outcomes):
    outcomes.emit("subagent_done", agent="ml_intern", model=None, files=0)
    row = _lines(outcomes)[0]
    assert "model" not in row
    assert row["files"] == 0, "a real zero must survive; only None is dropped"


# ── it can never hurt the bot ─────────────────────────────────────────────
def test_emit_never_raises_when_the_bus_is_unwritable(outcomes, monkeypatch):
    monkeypatch.setenv("ZARA_OUTCOMES_PATH", "/proc/definitely/not/writable/bus.jsonl")
    importlib.reload(outcomes)
    outcomes.emit("turn_done", tools=0)  # must not raise


def test_emit_never_raises_on_unserialisable_values(outcomes):
    class Weird:
        def __repr__(self):
            raise RuntimeError("even repr explodes")

    outcomes.emit("turn_done", thing=Weird())  # must not raise


def test_emit_never_raises_when_the_disk_write_fails(outcomes, monkeypatch):
    def boom(*a, **k):
        raise OSError("ENOSPC")

    monkeypatch.setattr("builtins.open", boom)
    outcomes.emit("turn_done", tools=0)  # must not raise


# ── kill switch ───────────────────────────────────────────────────────────
def test_disabled_writes_nothing(outcomes, monkeypatch):
    monkeypatch.setenv("ZARA_OUTCOMES", "0")
    importlib.reload(outcomes)
    outcomes.emit("turn_done", tools=0)
    assert _lines(outcomes) == []


def test_kill_switch_is_read_live_not_cached_at_import(outcomes, monkeypatch):
    """Owner must be able to stop the bus without a restart."""
    outcomes.emit("turn_done", tools=0)
    monkeypatch.setenv("ZARA_OUTCOMES", "0")
    outcomes.emit("turn_done", tools=1)          # no reload
    assert len(_lines(outcomes)) == 1


# ── bounded growth: root is a 6.9G card that hit 194M free ────────────────
def test_bus_rotates_at_the_cap(outcomes, monkeypatch):
    monkeypatch.setenv("ZARA_OUTCOMES_MAX_BYTES", "400")
    importlib.reload(outcomes)
    for i in range(40):
        outcomes.emit("turn_done", chat_id=55, i=i, pad="x" * 40)
    assert outcomes.bus_path().stat().st_size < 4000, "bus grew unbounded"
    assert outcomes.bus_path().with_name(
        outcomes.bus_path().name + ".1").exists(), "no rotated file kept"


def test_rotation_keeps_exactly_one_generation(outcomes, monkeypatch):
    monkeypatch.setenv("ZARA_OUTCOMES_MAX_BYTES", "200")
    importlib.reload(outcomes)
    for i in range(60):
        outcomes.emit("turn_done", i=i, pad="y" * 40)
    d = outcomes.bus_path().parent
    rotated = [p for p in d.iterdir() if ".jsonl." in p.name]
    assert len(rotated) == 1, "rotations accumulating: %r" % [p.name for p in rotated]


# ── privacy: the bus must not become a second copy of the conversation ────
def test_work_shaped_is_a_bool_and_the_text_never_lands(outcomes):
    msg = "rhea ko bolke ek mast portfolio generate kara na"
    outcomes.emit("turn_done", chat_id=55, tools=0,
                  work_shaped=outcomes.work_shaped(msg))
    raw = outcomes.bus_path().read_text(encoding="utf-8")
    assert '"work_shaped": true' in raw.replace("'", '"')
    assert "portfolio" not in raw, "user message text leaked onto the bus"


def test_work_shaped_matches_the_guard_definition(outcomes):
    # reuses legacy_guards.WORK_REQUEST_RX rather than inventing a second
    # definition of "this is work" that could drift from the guard's.
    assert outcomes.work_shaped("generate an website for a coffee brand")
    assert outcomes.work_shaped("fix the bug in recall")
    assert not outcomes.work_shaped("kaise ho")
    assert not outcomes.work_shaped("kuch nhi")


def test_work_shaped_never_raises_on_junk(outcomes):
    assert outcomes.work_shaped(None) is False
    assert outcomes.work_shaped("") is False


# ── the records the detectors in the spec actually need ───────────────────
def test_the_four_spec_detectors_can_be_evaluated_from_a_record(outcomes):
    """Replays today's real failures; each must be visible in a record."""
    outcomes.emit("subagent_done", agent="ml_intern", status="success",
                  chars=93, tools=9, files=0, model="gpt-oss:120b-cloud",
                  attempt=2, degraded=True)
    outcomes.emit("turn_done", chat_id=123456789, rounds=1, tools=0,
                  chars=32, dur_ms=32096, work_shaped=True, degraded=False)
    empty_briefing, work_no_tools = _lines(outcomes)

    assert empty_briefing["status"] == "success" and empty_briefing["chars"] < 300
    assert empty_briefing["degraded"] is True
    assert work_no_tools["tools"] == 0 and work_no_tools["work_shaped"] is True
