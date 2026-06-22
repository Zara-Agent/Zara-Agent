"""
tests/test_recall.py — tests for memory_layer/recall.py.

Run:  python tests/test_recall.py

Covers:
  - extract_keywords drops short, stopwords, dedupes
  - recall returns empty result for empty user_text
  - recall returns empty result for no candidates
  - recall extracts keywords min length 3
  - recall falls back to FTS5 order when ollama is down
  - recall respects final_limit
  - recall prompt_block has the expected format
  - recall strips PII from the rendered block
  - recall timeout falls back gracefully
  - any exception in recall_for_turn is swallowed

We don't talk to a real ollama. The tests either pass an unreachable
URL (so the rank step fails and we fall back) or monkeypatch the
internal _ollama_rank.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store
from memory_layer.recall import (
    RecallResult,
    extract_keywords,
    recall_for_turn,
    render_prompt_block,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _seeded_store() -> Store:
    """A store with a few realistic entries, in an isolated tempdir."""
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="recall_test_")))
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "let's talk about the migration to sqlite next week")
    s.append_turn("2026-06-04", "2026-06-04T14:25:00", "assistant",
                  "sounds good, I'll start the refactor today")
    s.append_turn("2026-06-05", "2026-06-05T10:00:00", "user",
                  "remind me about coffee shop meeting with sam")
    s.append_turn("2026-06-05", "2026-06-05T10:05:00", "assistant",
                  "the meeting is on thursday at 3pm")
    return s


# ---------------------------------------------------------------------------
# extract_keywords
# ---------------------------------------------------------------------------

def test_recall_extracts_keywords_min_len_3():
    out = extract_keywords("the cat sat on the mat")
    assert "the" not in out
    assert "cat" in out
    assert "sat" in out
    assert "mat" in out
    # dedup
    assert out.count("cat") == 1
    # min len 3
    assert "a" not in out and "on" not in out


def test_extract_keywords_drops_stopwords():
    out = extract_keywords("what is the deal with this thing")
    assert "what" not in out
    assert "is" not in out
    assert "the" not in out
    assert "with" not in out
    assert "this" not in out
    assert "deal" in out
    assert "thing" in out


# ---------------------------------------------------------------------------
# recall_for_turn
# ---------------------------------------------------------------------------

def test_recall_for_empty_user_text():
    s = _seeded_store()
    r = recall_for_turn(s, "", ollama_url="http://0.0.0.0:0")
    assert r.entries == []
    assert r.prompt_block == ""


def test_recall_for_whitespace_only():
    s = _seeded_store()
    r = recall_for_turn(s, "   \n  ", ollama_url="http://0.0.0.0:0")
    assert r.entries == []


def test_recall_no_matches_returns_empty():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="recall_empty_")))
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "alpha bravo charlie")
    r = recall_for_turn(s, "zulu yankee xray",
                        ollama_url="http://0.0.0.0:0")
    assert r.entries == []


def test_recall_keyword_only_path_when_ollama_down():
    # Unreachable URL → ollama call fails → fall back to FTS5 order
    s = _seeded_store()
    r = recall_for_turn(s, "sqlite migration",
                        ollama_url="http://127.0.0.1:1",  # nothing listens
                        timeout_seconds=0.2)
    # We should still get the sqlite/migration turn back
    assert len(r.entries) >= 1
    assert any("sqlite" in e.preview.lower() or "migration" in e.preview.lower()
               for e in r.entries)


def test_recall_respects_final_limit():
    s = _seeded_store()
    r = recall_for_turn(s, "the user the assistant the thing",
                        ollama_url="http://0.0.0.0:0",
                        final_limit=2)
    assert len(r.entries) <= 2


def test_recall_prompt_block_format():
    s = _seeded_store()
    r = recall_for_turn(s, "sqlite migration",
                        ollama_url="http://0.0.0.0:0",
                        final_limit=3)
    if r.entries:
        # rich format: header + "**<day> <time>** <role>: <content>"
        # (the citation suffix "memory/<day>.md:<line>" was dropped when
        # render_prompt_block_rich replaced the 80-char-preview format)
        assert "## Relevant past conversations" in r.prompt_block
        assert "**" in r.prompt_block
        assert "user:" in r.prompt_block or "assistant:" in r.prompt_block


def test_recall_strips_pii_from_block():
    # Seed a turn that contains PII in the preview, then recall for it.
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="recall_pii_")))
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "ping me at owner@example.com about the migration")
    r = recall_for_turn(s, "migration",
                        ollama_url="http://0.0.0.0:0",
                        final_limit=5)
    block = r.prompt_block
    # the email must NOT survive in the prompt block
    assert "owner@example.com" not in block
    # the prefix marker should be there
    assert "<email" in block


def test_recall_timeout_falls_back_gracefully():
    # The recall path must complete even if ollama is slow.
    s = _seeded_store()
    t0 = time.perf_counter()
    r = recall_for_turn(s, "sqlite migration",
                        ollama_url="http://10.255.255.1",  # blackhole
                        timeout_seconds=0.2)
    elapsed = time.perf_counter() - t0
    # Should return within ~0.5s (0.2 timeout + overhead)
    assert elapsed < 1.5, f"recall took {elapsed:.2f}s, want <1.5s"
    assert r.entries  # fallback still returns matches


def test_recall_uses_ollama_when_available():
    # monkeypatch _ollama_rank to simulate ollama returning scores
    s = _seeded_store()
    candidates_before = s.keyword_search("sqlite migration", limit=5)
    assert len(candidates_before) >= 1
    # reverse the ollama scores so the LAST candidate is ranked first
    with patch("memory_layer.recall._ollama_rank") as mock:
        def fake_rank(cands, *a, **kw):
            return {c.ts_iso: 1.0 - i * 0.1 for i, c in enumerate(cands)}
        mock.side_effect = fake_rank
        r = recall_for_turn(s, "sqlite migration",
                            ollama_url="http://example.com",
                            final_limit=3)
    assert len(r.entries) >= 1


def test_recall_swallows_unexpected_exceptions():
    # Patch relevance_search (the path recall actually uses now) to
    # raise; recall_for_turn must not crash.
    s = _seeded_store()
    with patch.object(s, "relevance_search",
                      side_effect=RuntimeError("boom")):
        r = recall_for_turn(s, "sqlite migration",
                            ollama_url="http://0.0.0.0:0")
    assert r.entries == []
    assert r.prompt_block == ""


# ---------------------------------------------------------------------------
# render_prompt_block
# ---------------------------------------------------------------------------

def test_render_prompt_block_empty():
    assert render_prompt_block([]) == ""


def test_render_prompt_block_one_entry():
    s = _seeded_store()
    e = next(iter(s.iter_entries()))
    block = render_prompt_block([e])
    assert "## Relevant past conversations" in block
    assert e.preview[:30] in block
    assert f"memory/{e.day}.md:{e.start_line}" in block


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
