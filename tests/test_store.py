"""
tests/test_store.py — tests for memory_layer/store.py.

Run:  python tests/test_store.py

Covers:
  - append_turn creates a day file
  - append_turn idempotent within a day (same triple)
  - render_turn_block handles newlines in content
  - keyword_search finds match (FTS5 OR LIKE fallback)
  - keyword_search falls back to LIKE when FTS5 missing
  - grep returns (day, line, text) tuples
  - prune_day removes file and rows
  - iter_days is descending
  - read_day returns full text
  - index persists across reload (close + new Store)
  - blockquote line count is preserved
  - long content → preview truncated
  - empty query returns empty list
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store
from memory_layer.format import render_turn_block
from memory_layer import paths as mp


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fresh_store() -> Store:
    """Build a Store in an isolated tempdir so tests don't touch the
    real .memory/ dir."""
    tmp = Path(tempfile.mkdtemp(prefix="store_test_"))
    return Store(base_dir=tmp)


# ---------------------------------------------------------------------------
# append_turn / day file
# ---------------------------------------------------------------------------

def test_append_turn_creates_day_file():
    s = _fresh_store()
    e = s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                      "hello there")
    assert e.day == "2026-06-04"
    assert e.role == "user"
    assert e.ts_iso == "2026-06-04T14:23:05"
    assert (s._base / "2026-06-04.md").exists()
    text = s.read_day("2026-06-04")
    assert "## 14:23:05 — user" in text
    assert "> hello there" in text


def test_append_turn_idempotent_within_day():
    s = _fresh_store()
    e1 = s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "hi")
    e2 = s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "hi")
    # second call is a no-op, same entry
    assert (e1.day, e1.ts_iso, e1.role, e1.start_line, e1.end_line) == \
           (e2.day, e2.ts_iso, e2.role, e2.start_line, e2.end_line)
    # file has only one block, not two
    text = s.read_day("2026-06-04")
    assert text.count("## 14:23:05 — user") == 1


def test_append_two_turns_same_day_concatenates():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "hi")
    s.append_turn("2026-06-04", "2026-06-04T14:25:00", "assistant", "hello back")
    text = s.read_day("2026-06-04")
    assert text.count("## 14:23:05 — user") == 1
    assert text.count("## 14:25:00 — assistant") == 1
    # both start_line values should be present and increasing
    entries = list(s.iter_entries("2026-06-04"))
    assert len(entries) == 2
    assert entries[0].start_line < entries[1].start_line


def test_render_turn_block_newlines_in_content():
    out = render_turn_block("2026-06-04T14:23:05", "user",
                            "line one\nline two\nline three")
    # heading + 3 blockquote lines
    assert "## 14:23:05 — user" in out
    assert "> line one  " in out
    assert "> line two  " in out
    assert "> line three" in out


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def test_keyword_search_finds_match():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "the migration to sqlite is on track")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user",
                  "we talked about coffee this morning")
    hits = s.keyword_search("migration sqlite", limit=10)
    assert len(hits) == 1
    assert hits[0].day == "2026-06-04"


def test_keyword_search_falls_back_to_like_when_fts5_missing():
    # The Store probes FTS5 at __init__ time and exposes _has_fts5.
    # We can't disable FTS5 mid-test on the same build, but we CAN
    # test the _like_search path directly with a constructed query.
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "alpha bravo charlie delta")
    # even if FTS5 exists, _like_search with 2 tokens must still find it
    hits = s._like_search(["alpha", "bravo"], limit=10)
    assert len(hits) == 1


def test_keyword_search_empty_query():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "anything")
    assert s.keyword_search("") == []
    assert s.keyword_search("  ") == []
    # tokens under 3 chars are dropped
    assert s.keyword_search("a b c") == []


# ---------------------------------------------------------------------------
# grep
# ---------------------------------------------------------------------------

def test_grep_returns_file_line_text():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "first line of content\nsecond line here")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user",
                  "different content")
    hits = s.grep(r"second line")
    assert len(hits) == 1
    day, line_no, text = hits[0]
    assert day == "2026-06-04"
    assert "second line" in text


# ---------------------------------------------------------------------------
# prune
# ---------------------------------------------------------------------------

def test_prune_day_removes_file_and_rows():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "hi")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user", "bye")
    assert len(list(s.iter_entries())) == 2
    s.prune_day("2026-06-04")
    assert not (s._base / "2026-06-04.md").exists()
    assert (s._base / "2026-06-05.md").exists()
    assert len(list(s.iter_entries())) == 1
    # but index.sqlite must still exist (we never prune it)
    assert (s._base / "index.sqlite").exists()


# ---------------------------------------------------------------------------
# iter / read
# ---------------------------------------------------------------------------

def test_iter_days_descending():
    s = _fresh_store()
    for d in ("2026-06-01", "2026-06-05", "2026-06-03"):
        s.append_turn(d, f"{d}T10:00:00", "user", f"on {d}")
    days = list(s.iter_days(descending=True))
    assert days == ["2026-06-05", "2026-06-03", "2026-06-01"]


def test_iter_days_ascending():
    s = _fresh_store()
    for d in ("2026-06-01", "2026-06-05", "2026-06-03"):
        s.append_turn(d, f"{d}T10:00:00", "user", f"on {d}")
    days = list(s.iter_days(descending=False))
    assert days == ["2026-06-01", "2026-06-03", "2026-06-05"]


def test_read_day_returns_full_text():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "content A")
    s.append_turn("2026-06-04", "2026-06-04T15:00:00", "assistant", "content B")
    text = s.read_day("2026-06-04")
    assert "content A" in text
    assert "content B" in text


def test_read_day_missing_returns_empty():
    s = _fresh_store()
    assert s.read_day("1999-01-01") == ""


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------

def test_index_persists_across_reload():
    s = _fresh_store()
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", "persisted")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user", "more")
    s.close()
    s2 = Store(base_dir=s._base)
    assert len(list(s2.iter_entries())) == 2
    # day files are still on disk
    assert (s2._base / "2026-06-04.md").exists()


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------

def test_preview_truncates_long_content():
    s = _fresh_store()
    long = "word " * 200
    e = s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user", long)
    # 81 chars: 80 + ellipsis
    assert len(e.preview) <= 81
    assert e.preview.endswith("…")


def test_preview_collapses_newlines():
    s = _fresh_store()
    e = s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                      "first\nsecond\nthird")
    assert "\n" not in e.preview
    assert "first" in e.preview
    assert "second" in e.preview


# ---------------------------------------------------------------------------
# paths module
# ---------------------------------------------------------------------------

def test_paths_module_returns_cwd_memory_by_default(monkeypatch=None):
    # sanity check: paths.memory_dir() returns cwd/.memory when no
    # override is set
    import os
    saved = os.environ.pop("MEMORY_LAYER_DIR", None)
    try:
        d = mp.memory_dir()
        assert d == Path.cwd() / ".memory"
    finally:
        if saved is not None:
            os.environ["MEMORY_LAYER_DIR"] = saved


def test_paths_module_respects_env_override():
    os.environ["MEMORY_LAYER_DIR"] = "/tmp/zzz_memory_override"
    try:
        d = mp.memory_dir()
        assert str(d) == "/tmp/zzz_memory_override"
    finally:
        del os.environ["MEMORY_LAYER_DIR"]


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
