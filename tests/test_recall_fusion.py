"""tests/test_recall_fusion.py — the fused recall path end to end.

Drives memory_layer.recall.recall_for_turn against a fake store, so no
Ollama, no sqlite and no network are involved. Covers the wiring the unit
tests in test_fusion.py cannot: that the arms are actually built, that the
junk filter runs before ranking, that the facts layer renders, and that the
kill switch really falls back.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.recall import (  # noqa: E402
    _age_days, _facts_block, _fuse_arms, _fusion_enabled, recall_for_turn,
)
from memory_layer.store import IndexEntry  # noqa: E402


def _entry(day, ts, role="user", preview=""):
    return IndexEntry(day=day, ts_iso=f"{day}T{ts}", role=role,
                      start_line=1, end_line=2, preview=preview[:80])


class FakeSemantic:
    def __init__(self, hits=(), boom=False):
        self._hits, self._boom = list(hits), boom

    def search(self, query, *, limit=10, **kw):
        if self._boom:
            raise RuntimeError("embedding model missing")
        return self._hits[:limit]


class FakeStore:
    """Just enough Store surface for the recall path."""

    def __init__(self, rows, semantic=None, facts_provider=None):
        # rows: {(day, ts_iso, role): content}
        self._rows = rows
        self._kw = list(rows)
        if semantic is not None:
            self.semantic = semantic
        if facts_provider is not None:
            self.facts_provider = facts_provider

    def relevance_search(self, query, limit=20):
        out = []
        for (day, ts_iso, role), content in list(self._rows.items())[:limit]:
            e = IndexEntry(day=day, ts_iso=ts_iso, role=role,
                           start_line=1, end_line=2, preview=content[:80])
            out.append((e, content, 1.0))
        return out

    def get_entry(self, day, ts_iso, role):
        if (day, ts_iso, role) not in self._rows:
            return None
        c = self._rows[(day, ts_iso, role)]
        return IndexEntry(day=day, ts_iso=ts_iso, role=role,
                          start_line=1, end_line=2, preview=c[:80])

    def get_content(self, day, ts_iso, role):
        return self._rows.get((day, ts_iso, role), "")


def _rows(*specs):
    return {(d, f"{d}T{t}", r): c for d, t, r, c in specs}


ROWS = _rows(
    ("2026-08-01", "10:00:00", "user", "the ollama update wiped the embedding model"),
    ("2026-08-02", "11:00:00", "user", "owner weight tracking chart for august"),
    ("2026-07-01", "09:00:00", "user", "frieren is the best anime this season"),
)


def _run(store, text="what happened to the embedding model", chat_id=123456789, **kw):
    return recall_for_turn(store, text, ollama_url="", chat_id=chat_id, **kw)


# ── arms ───────────────────────────────────────────────────────────────────

def test_keyword_only_still_recalls():
    res = _run(FakeStore(ROWS))
    assert res.entries and "Relevant past conversations" in res.prompt_block


def test_vector_arm_contributes_a_turn_keyword_missed():
    """A turn the keyword arm never returned must be hydrated and fused in."""
    extra = ("2026-08-05", "2026-08-05T12:00:00", "user")
    rows = dict(ROWS); rows[extra] = "nomic vanished after the ollama selfupdate"
    store = FakeStore(rows, semantic=FakeSemantic([(*extra, 0.91)]))
    # keyword arm only sees the first 3
    store._rows = rows
    store.relevance_search = lambda q, limit=20: [
        (IndexEntry(day=k[0], ts_iso=k[1], role=k[2], start_line=1,
                    end_line=2, preview=rows[k][:80]), rows[k], 1.0)
        for k in list(ROWS)
    ]
    res = _run(store)
    days = [e.day for e in res.entries]
    assert "2026-08-05" in days, days


def test_dead_semantic_index_degrades_to_keyword():
    """The 2026-07-29 failure mode must stay non-fatal."""
    res = _run(FakeStore(ROWS, semantic=FakeSemantic(boom=True)))
    assert res.entries, "a dead embedding model broke recall entirely"


def test_semantic_hit_for_a_turn_that_no_longer_exists_is_skipped():
    store = FakeStore(ROWS, semantic=FakeSemantic(
        [("1999-01-01", "1999-01-01T00:00:00", "user", 0.99)]))
    res = _run(store)
    assert all(e.day != "1999-01-01" for e in res.entries)


# ── the junk filter now runs before ranking ────────────────────────────────

def test_tool_plumbing_never_reaches_the_block():
    rows = dict(ROWS)
    rows[("2026-08-03", "2026-08-03T10:00:00", "user")] = (
        '<tool_response>{"ok": false}</tool_response> embedding model')
    res = _run(FakeStore(rows))
    assert "<tool_response>" not in res.prompt_block


def test_self_echo_is_dropped():
    q = "what happened to the embedding model"
    rows = dict(ROWS)
    rows[("2026-08-04", "2026-08-04T10:00:00", "user")] = q
    res = _run(FakeStore(rows), text=q)
    assert all(rows.get((e.day, e.ts_iso, e.role)) != q for e in res.entries)


def test_canned_deflection_is_dropped():
    rows = dict(ROWS)
    rows[("2026-08-06", "2026-08-06T10:00:00", "assistant")] = (
        "you haven't set any reminders about the embedding model")
    res = _run(FakeStore(rows))
    assert "haven't set any reminders" not in res.prompt_block


def test_vector_only_hits_are_filtered_too():
    """Junk must not sneak in through the arm that skips the keyword path."""
    bad = ("2026-08-07", "2026-08-07T10:00:00", "user")
    rows = dict(ROWS); rows[bad] = '<tool_call> embedding model </tool_call>'
    store = FakeStore(rows, semantic=FakeSemantic([(*bad, 0.99)]))
    store.relevance_search = lambda q, limit=20: [
        (IndexEntry(day=k[0], ts_iso=k[1], role=k[2], start_line=1,
                    end_line=2, preview=rows[k][:80]), rows[k], 1.0)
        for k in list(ROWS)
    ]
    res = _run(store)
    assert "<tool_call>" not in res.prompt_block


# ── facts layer ────────────────────────────────────────────────────────────

def test_facts_block_renders():
    store = FakeStore(ROWS, facts_provider=lambda q, n, c: [
        ("location", "City, State, India"), ("name", "Owner")])
    res = _run(store)
    assert "## Facts on file" in res.prompt_block
    assert "City" in res.prompt_block


def test_facts_block_is_absent_without_a_provider():
    assert "Facts on file" not in _run(FakeStore(ROWS)).prompt_block


def test_facts_need_a_chat_id():
    """Facts are per-chat; with no chat_id there is nothing correct to show."""
    store = FakeStore(ROWS, facts_provider=lambda q, n, c: [("k", "v")])
    assert "Facts on file" not in _run(store, chat_id=None).prompt_block


def test_broken_facts_provider_does_not_break_recall():
    def boom(q, n, c):
        raise RuntimeError("facts db locked")
    res = _run(FakeStore(ROWS, facts_provider=boom))
    assert res.entries and "Facts on file" not in res.prompt_block


def test_facts_block_respects_limit():
    store = FakeStore(ROWS, facts_provider=lambda q, n, c: [
        (f"k{i}", f"v{i}") for i in range(10)])
    assert _facts_block(store, "x", limit=2, chat_id=1).count("\n- ") == 2


def test_facts_block_skips_empty_rows():
    store = FakeStore(ROWS, facts_provider=lambda q, n, c: [("", "x"), ("k", "")])
    assert _facts_block(store, "x", chat_id=1) == ""


# ── kill switch ────────────────────────────────────────────────────────────

def test_kill_switch_toggles():
    old = os.environ.get("ZARA_MAG_FUSION")
    try:
        os.environ["ZARA_MAG_FUSION"] = "0"
        assert _fusion_enabled() is False
        res = _run(FakeStore(ROWS, semantic=FakeSemantic(
            [("2026-07-01", "2026-07-01T09:00:00", "user", 0.8)])))
        assert res.entries, "fallback path returned nothing"
        os.environ["ZARA_MAG_FUSION"] = "1"
        assert _fusion_enabled() is True
    finally:
        if old is None:
            os.environ.pop("ZARA_MAG_FUSION", None)
        else:
            os.environ["ZARA_MAG_FUSION"] = old


def test_fusion_on_by_default():
    old = os.environ.pop("ZARA_MAG_FUSION", None)
    try:
        assert _fusion_enabled() is True
    finally:
        if old is not None:
            os.environ["ZARA_MAG_FUSION"] = old


# ── helpers ────────────────────────────────────────────────────────────────

def test_age_days():
    import datetime as dt
    assert _age_days("2026-08-01", now=dt.date(2026, 8, 18)) == 17.0
    assert _age_days("2026-08-18", now=dt.date(2026, 8, 18)) == 0.0
    assert _age_days("garbage") == 0.0
    assert _age_days("2027-01-01", now=dt.date(2026, 8, 18)) == 0.0  # clamped


def test_recall_never_raises_on_a_broken_store():
    class Broken:
        def relevance_search(self, *a, **k):
            raise RuntimeError("index corrupt")
    res = recall_for_turn(Broken(), "anything", ollama_url="")
    assert res.entries == [] and res.prompt_block == ""


def test_empty_query_returns_nothing():
    assert recall_for_turn(FakeStore(ROWS), "   ", ollama_url="").entries == []


def test_fuse_arms_returns_renderer_shape():
    store = FakeStore(ROWS)
    out = _fuse_arms(store, store.relevance_search("x"), [], "x", final_limit=2)
    assert len(out) == 2
    for entry, content, score in out:
        assert isinstance(entry, IndexEntry) and isinstance(content, str)
        assert isinstance(score, float)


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
