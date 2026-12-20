"""Tests for relevance_search + the new rich recall path.

The old recall ANDed all keywords (long queries matched nothing),
ordered by recency only (bm25 ignored), and injected 80-char
previews.  These tests prove the replacement:

  - OR matching: a query where only SOME tokens match still recalls.
  - Relevance beats recency: a strong old match outranks a weak new one.
  - Full content is returned/injected, not the preview crumb.
  - recall_for_turn produces a rich prompt block with no LLM needed.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store
from memory_layer.recall import recall_for_turn


def _mk_store(tmp: str) -> Store:
    s = Store(base_dir=Path(tmp))
    # an old, highly relevant turn (every content word matches the query)
    s.append_turn("2026-05-01", "2026-05-01T10:00:00", "user",
                  "I want to visit the matcha cafe in indiranagar with sam "
                  "next month, the one with the green tea cheesecake")
    # a recent, barely relevant turn (only 'matcha' matches)
    s.append_turn("2026-06-09", "2026-06-09T10:00:00", "user",
                  "matcha is overrated honestly")
    # noise
    s.append_turn("2026-06-08", "2026-06-08T10:00:00", "assistant",
                  "here's the weather for today, sunny and 31 degrees")
    return s


def test_or_matching_partial_tokens_still_recall():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = _mk_store(tmp)
        # 'zanzibar' matches nothing; AND semantics would return [].
        hits = s.relevance_search("matcha cafe zanzibar trip")
        assert hits, "OR matching should still surface the matcha turns"
        s.close()


def test_relevance_beats_recency():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = _mk_store(tmp)
        hits = s.relevance_search("matcha cafe indiranagar cheesecake")
        assert hits
        top_entry, top_content, _ = hits[0]
        assert "indiranagar" in top_content, (
            f"expected the old-but-relevant turn first, got: {top_content!r}")
        s.close()


def test_full_content_returned_not_preview():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = _mk_store(tmp)
        hits = s.relevance_search("matcha cheesecake")
        assert hits
        _, content, _ = hits[0]
        # The full turn is >80 chars; the preview would have been cut.
        assert "cheesecake" in content and len(content) > 80
        s.close()


def test_recall_for_turn_rich_block_no_llm():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = _mk_store(tmp)
        rr = recall_for_turn(s, "should we go to that matcha cafe?",
                             ollama_url="")  # no LLM available — must still work
        assert rr.prompt_block, "expected a prompt block"
        assert "Relevant past conversations" in rr.prompt_block
        assert "indiranagar" in rr.prompt_block, (
            f"block should carry real content: {rr.prompt_block!r}")
        assert rr.entries
        s.close()


def test_no_match_returns_empty():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = _mk_store(tmp)
        rr = recall_for_turn(s, "qqq zzz xxx", ollama_url="")
        assert rr.prompt_block == ""
        assert rr.entries == []
        s.close()


def test_self_reference_high_similarity_substring_filtered():
    # Test that a stored turn that is a high-similarity substring of the query is filtered out.
    stored_turn = "the quick brown fox jumps over the lazy dog"
    query = "the quick brown fox jumps over the lazy dog today"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = Store(base_dir=Path(tmp))
        # Use today's date to avoid recency bias affecting the ranking
        s.append_turn("2026-08-27", "2026-08-27T10:00:00", "user", stored_turn)
        rr = recall_for_turn(s, query, ollama_url="")  # no LLM available
        assert rr.prompt_block == "", f"Expected empty prompt block, got: {rr.prompt_block!r}"
        assert rr.entries == [], f"Expected empty entries, got: {rr.entries}"


def test_self_reference_low_ratio_substring_filtered():
    # A short stored turn that is a substring of a much longer query must be
    # filtered out too. The old code required ratio > 0.8, which missed cases
    # where a brief stored turn sits inside a long query (low ratio).
    stored_turn = "hello"
    query = "hello there how are you doing today this is a long message about everything"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = Store(base_dir=Path(tmp))
        s.append_turn("2026-08-27", "2026-08-27T10:00:00", "user", stored_turn)
        rr = recall_for_turn(s, query, ollama_url="")
        assert rr.prompt_block == "", f"Expected empty prompt block, got: {rr.prompt_block!r}"
        assert rr.entries == [], f"Expected empty entries, got: {rr.entries}"


def test_self_reference_short_query_long_stored_turn_filtered():
    # The bug: a short query like "hello" matching a long stored turn
    # "hello world how are you today this is a long message" was NOT filtered
    # because the old code only checked `len(q) > 12 and q in c`.
    # This test verifies the fix: short query that's a prefix of a substantially
    # longer stored turn should be filtered as self-reference.
    stored_turn = "hello world how are you today this is a long message about nothing"
    query = "hello"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = Store(base_dir=Path(tmp))
        s.append_turn("2026-08-27", "2026-08-27T10:00:00", "user", stored_turn)
        rr = recall_for_turn(s, query, ollama_url="")
        assert rr.prompt_block == "", f"Expected empty prompt block, got: {rr.prompt_block!r}"
        assert rr.entries == [], f"Expected empty entries, got: {rr.entries}"


def test_normal_follow_up_not_filtered():
    # Normal follow-ups like "hello" -> "hello there" should NOT be filtered.
    # The content is not substantially longer than the query.
    # Using "hello" (5 chars) which produces keywords with min_len=3.
    stored_turn = "hello there how are you"
    query = "hello"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = Store(base_dir=Path(tmp))
        s.append_turn("2026-08-27", "2026-08-27T10:00:00", "user", stored_turn)
        rr = recall_for_turn(s, query, ollama_url="")
        assert rr.prompt_block != "", f"Expected non-empty prompt block, got empty"
        assert rr.entries, f"Expected entries, got empty"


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
        except Exception as exc:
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
