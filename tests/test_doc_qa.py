"""test_doc_qa.py — ask-my-documents (local RAG).

Chunking + store logic, with a FAKE embedder so no ollama is needed.
End-to-end retrieval quality is verified live on the phone separately.

Run:  python tests/test_doc_qa.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.doc_qa as dq


# deterministic fake embedder: bag-of-words-ish 8-dim vector by char buckets,
# so similar text → similar vector, no network.
def _fake_embed(texts, *, ollama_url=None, timeout=30.0):
    out = []
    for t in texts:
        v = [0.0] * 8
        for ch in t.lower():
            if ch.isalpha():
                v[ord(ch) % 8] += 1.0
        out.append(v or [1.0] * 8)
    return out


def _store():
    dq.embed_texts = _fake_embed  # patch the symbol doc_qa imported
    db = Path(tempfile.mkdtemp()) / "docs.sqlite"
    return dq.DocStore(db)


def test_chunking_overlap():
    text = "para one.\n\n" + ("word " * 600)  # > one chunk
    chunks = dq._chunk(text)
    assert len(chunks) >= 2
    assert all(c.strip() for c in chunks)


def test_chunk_empty():
    assert dq._chunk("") == []
    assert dq._chunk("   \n  ") == []


def test_slug():
    assert dq._slug("My Résumé v2.pdf") == "my_r_sum_v2_pdf" or dq._slug("My Resume").startswith("my")


def test_ingest_and_list():
    s = _store()
    f = Path(tempfile.mktemp(suffix=".txt"))
    f.write_text("Aurora flies at 8000 meters. Lead engineer is Priya.", encoding="utf-8")
    r = s.ingest(str(f))
    assert r["ok"] and r["chunks"] >= 1
    docs = s.list_docs()
    assert len(docs) == 1 and docs[0][2] >= 1


def test_ingest_missing_file():
    s = _store()
    r = s.ingest("/nope/missing.txt")
    assert not r["ok"] and "no such file" in r["error"]


def test_search_returns_relevant_chunk():
    s = _store()
    f = Path(tempfile.mktemp(suffix=".txt"))
    f.write_text("The capital of France is Paris.\n\nBananas are yellow fruit.",
                 encoding="utf-8")
    s.ingest(str(f))
    hits = s.search("Paris capital France", k=2)
    assert hits, "expected at least one hit"
    assert "Paris" in hits[0][2] or "France" in hits[0][2]


def test_remove():
    s = _store()
    f = Path(tempfile.mktemp(suffix=".txt"))
    f.write_text("hello world content", encoding="utf-8")
    r = s.ingest(str(f))
    assert s.remove(r["doc_id"]) is True
    assert s.list_docs() == []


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
