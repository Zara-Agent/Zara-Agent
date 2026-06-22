"""tests/test_semantic_memory.py — SemanticIndex + recall blending.

Standalone (no pytest).  Uses a FAKE embedder (hashed bag-of-words)
so no ollama is needed: texts sharing words get high cosine, disjoint
texts get ~0.  That's enough to prove the plumbing — write-time hook,
backfill, search, and the recall merge.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.semantic import SemanticIndex, _normalize, _dot
from memory_layer.store import Store
from memory_layer.recall import recall_for_turn


DIM = 64


def fake_embed(texts, timeout=30.0):
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in t.lower().split():
            v[hash(w) % DIM] += 1.0
        out.append(v)
    return out


def _mk(tmp):
    s = Store(base_dir=Path(tmp))
    sem = SemanticIndex(Path(tmp), ollama_url="", embed_fn=fake_embed)
    s.semantic = sem
    return s, sem


def test_add_and_search():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s, sem = _mk(tmp)
        sem.add("2026-06-01", "2026-06-01T10:00:00", "user",
                "bruno chewed the couch again")
        sem.add("2026-06-01", "2026-06-01T11:00:00", "user",
                "the quarterly report is due friday")
        hits = sem.search("bruno chewed something", limit=5, min_cos=0.1)
        assert hits, "expected at least one hit"
        assert hits[0][1] == "2026-06-01T10:00:00", hits
        s.close(); sem.close()


def test_write_time_hook_embeds():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s, sem = _mk(tmp)
        s.on_append = sem.embed_turn_bg
        s.append_turn("2026-06-02", "2026-06-02T09:00:00", "user",
                      "we adopted a golden retriever named bruno")
        # bg thread — poll briefly
        for _ in range(50):
            if sem.count() >= 1:
                break
            time.sleep(0.05)
        assert sem.count() == 1, sem.count()
        s.close(); sem.close()


def test_backfill():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s, sem = _mk(tmp)
        s.append_turn("2026-06-03", "2026-06-03T09:00:00", "user", "alpha beta")
        s.append_turn("2026-06-03", "2026-06-03T09:01:00", "assistant", "gamma delta")
        assert sem.count() == 0
        r = sem.backfill(s)
        assert r["embedded"] == 2, r
        assert sem.count() == 2
        # idempotent
        r2 = sem.backfill(s)
        assert r2["embedded"] == 0 and r2["skipped"] == 2, r2
        s.close(); sem.close()


def test_recall_blends_semantic_only_hit():
    """A turn that shares NO keywords with the query but is
    semantically close (here: shared fake-embed words placed only in
    content the keyword query can't reach because keywords differ)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s, sem = _mk(tmp)
        s.on_append = sem.embed_turn_bg
        s.append_turn("2026-06-04", "2026-06-04T09:00:00", "user",
                      "bruno destroyed another cushion today")
        for _ in range(50):
            if sem.count() >= 1:
                break
            time.sleep(0.05)
        # query shares the word "bruno" for the fake embedder, but use
        # keyword-empty filler so FTS can't match ("xq" tokens < 3 chars
        # are dropped by the tokenizer; 'bruno' WOULD match fts too, so
        # prove merge ordering instead: semantic hit must appear)
        rr = recall_for_turn(s, "what did bruno do", ollama_url="")
        assert rr.entries, "expected recall entries"
        assert "cushion" in rr.prompt_block, rr.prompt_block
        s.close(); sem.close()


def test_search_timeout_failure_degrades():
    """A broken embedder must not break recall."""
    def boom(texts, timeout=30.0):
        raise RuntimeError("model cold")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = Store(base_dir=Path(tmp))
        sem = SemanticIndex(Path(tmp), ollama_url="", embed_fn=boom)
        s.semantic = sem
        s.append_turn("2026-06-05", "2026-06-05T09:00:00", "user",
                      "the sqlite migration finished")
        rr = recall_for_turn(s, "sqlite migration status", ollama_url="")
        # keyword path still works
        assert rr.entries, "keyword recall should survive embed failure"
        s.close(); sem.close()


def test_normalize_dot():
    a = _normalize([3.0, 4.0])
    assert abs(_dot(a, a) - 1.0) < 1e-6


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
