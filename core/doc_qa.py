"""core/doc_qa.py — ask-my-documents (local RAG).

Owner drops a document (PDF / txt / md / code) and then asks questions
about it. Small docs fit in the model's context and ``read_pdf``/``read_file``
already cover those; this module is the missing half — documents too big
for the context window. It chunks the text, embeds every chunk with the
SAME local ``nomic-embed-text`` model the memory layer uses (localhost
Ollama, never crosses the tunnel), retrieves the top-k chunks for a
question, and synthesises a CITED answer.

Design mirrors memory_layer/semantic.py:
  - local only (embeddings + synthesis are localhost Ollama)
  - no numpy — pure-python normalized float32 dot products
  - rebuildable — everything lives in ``~/.agent_data/docs.sqlite``;
    deleting it just drops the indexed docs.
"""
from __future__ import annotations

import array
import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

import requests

from core.config import OLLAMA_URL, MODEL
from memory_layer.semantic import embed_texts, _normalize, _dot

logger = logging.getLogger(__name__)

_DB_PATH = Path.home() / ".agent_data" / "docs.sqlite"

_CHUNK_CHARS = 1200
_CHUNK_OVERLAP = 200


# ── chunking ────────────────────────────────────────────────────────────────
def _chunk(text: str) -> list[str]:
    """Split into ~1200-char chunks with 200-char overlap, preferring
    paragraph/sentence boundaries so a chunk doesn't cut mid-thought."""
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not text:
        return []
    chunks, i, n = [], 0, len(text)
    while i < n:
        end = min(i + _CHUNK_CHARS, n)
        if end < n:
            # back up to the last paragraph/sentence break in the tail
            window = text[i:end]
            brk = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if brk > _CHUNK_CHARS // 2:
                end = i + brk + 1
        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)
        if end <= i:
            break
        i = max(end - _CHUNK_OVERLAP, end) if end < n else end
    return chunks


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:48] or "doc"


# ── store ───────────────────────────────────────────────────────────────────
class DocStore:
    def __init__(self, db_path: Path | str = _DB_PATH) -> None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(p), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS docs (
                    doc_id TEXT PRIMARY KEY, name TEXT, path TEXT,
                    added_ts REAL, n_chunks INTEGER
                )""")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id TEXT, idx INTEGER, text TEXT, vec BLOB,
                    PRIMARY KEY (doc_id, idx)
                )""")
            self._conn.commit()

    def list_docs(self) -> list[tuple[str, str, int]]:
        with self._lock:
            return [(r[0], r[1], r[2]) for r in self._conn.execute(
                "SELECT doc_id, name, n_chunks FROM docs ORDER BY added_ts DESC")]

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def ingest(self, path: str) -> dict:
        """Read, chunk, embed and store a document. Returns a status dict."""
        p = Path(path).expanduser()
        if not p.exists() or not p.is_file():
            return {"ok": False, "error": f"no such file: {p}"}
        text = _read_any(p)
        if not text or not text.strip():
            return {"ok": False, "error": "no extractable text (scanned image?)"}
        chunks = _chunk(text)
        if not chunks:
            return {"ok": False, "error": "nothing to index after chunking"}
        try:
            vecs = embed_texts(chunks, ollama_url=OLLAMA_URL, timeout=120.0)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"embedding failed: {e}"}
        doc_id = _slug(p.stem)
        with self._lock:
            # replace any prior version of this doc
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.execute(
                "INSERT OR REPLACE INTO docs (doc_id, name, path, added_ts, n_chunks)"
                " VALUES (?,?,?,?,?)",
                (doc_id, p.name, str(p), time.time(), len(chunks)))
            for idx, (c, v) in enumerate(zip(chunks, vecs)):
                self._conn.execute(
                    "INSERT OR REPLACE INTO chunks (doc_id, idx, text, vec)"
                    " VALUES (?,?,?,?)", (doc_id, idx, c, _normalize(v).tobytes()))
            self._conn.commit()
        return {"ok": True, "doc_id": doc_id, "name": p.name, "chunks": len(chunks)}

    def search(self, question: str, *, doc_id: Optional[str] = None,
               k: int = 6) -> list[tuple[str, int, str, float]]:
        """Return ``[(doc_id, idx, text, cosine)]`` best-first."""
        try:
            qv = _normalize(embed_texts([question], ollama_url=OLLAMA_URL,
                                        timeout=20.0)[0])
        except Exception as e:  # noqa: BLE001
            logger.warning("doc_qa: query embed failed: %s", e)
            return []
        sql = "SELECT doc_id, idx, text, vec FROM chunks"
        params: tuple = ()
        if doc_id:
            sql += " WHERE doc_id=?"
            params = (doc_id,)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        scored = []
        for did, idx, text, blob in rows:
            v = array.array("f")
            v.frombytes(blob)
            if len(v) != len(qv):
                continue
            scored.append((did, idx, text, _dot(qv, v)))
        scored.sort(key=lambda x: x[3], reverse=True)
        return scored[:k]


def _read_any(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        try:
            from utils import extract_pdf_text
            return extract_pdf_text(str(p), max_chars=400_000) or ""
        except Exception as e:  # noqa: BLE001
            logger.warning("doc_qa: pdf read failed: %s", e)
            return ""
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:  # noqa: BLE001
        return ""


# ── synthesis ────────────────────────────────────────────────────────────────
def answer(question: str, *, doc_id: Optional[str] = None, k: int = 6) -> str:
    """Retrieve top-k chunks and synthesise a cited answer."""
    store = get_store()
    hits = store.search(question, doc_id=doc_id, k=k)
    if not hits:
        return ("I don't have anything indexed to answer that. Index a "
                "document first (index_document), then ask.")
    by_name = {d[0]: d[1] for d in store.list_docs()}
    context_parts, sources = [], []
    for n, (did, idx, text, cos) in enumerate(hits, 1):
        nm = by_name.get(did, did)
        context_parts.append(f"[{n}] (from {nm}, part {idx + 1}):\n{text}")
        sources.append(f"[{n}] {nm} · part {idx + 1}")
    context = "\n\n".join(context_parts)
    system = (
        "You answer questions using ONLY the provided document excerpts. "
        "Cite the excerpts you use inline with [1], [2], etc. If the answer "
        "isn't in the excerpts, say so plainly — do not invent. Be concise "
        "and direct.")
    user = f"Question: {question}\n\nExcerpts:\n{context}\n\nAnswer (cite inline):"
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": MODEL,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                  "stream": False,
                  "options": {"temperature": 0.2, "num_ctx": 16384}},
            timeout=90)
        resp.raise_for_status()
        out = resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:  # noqa: BLE001
        return f"[error] answer synthesis failed: {e}\n\nTop excerpt:\n{hits[0][2][:800]}"
    return (out or "(no answer produced)") + "\n\n**Sources:**\n" + "\n".join(sources)


# ── singleton ────────────────────────────────────────────────────────────────
_store: Optional[DocStore] = None
_store_lock = threading.Lock()


def get_store() -> DocStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = DocStore()
    return _store
