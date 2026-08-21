"""memory_layer/semantic.py — embedding-based semantic memory.

Keyword recall (FTS5 in store.relevance_search) only finds turns that
share *words* with the query.  "what did I say about my dog?" never
finds "Bruno chewed the couch again".  This module adds the missing
half: every turn gets a vector from a local embedding model
(`nomic-embed-text` via Ollama, never leaves the phone), and recall
blends cosine similarity with the keyword score.

Design constraints (same as the rest of the memory layer):

  - **local only** — embeddings come from localhost Ollama. Nothing
    crosses the tunnel.
  - **never block the reply path** — write-time embedding runs in a
    daemon thread; query-time embedding has a hard timeout and any
    failure degrades to keyword-only recall.
  - **rebuildable** — vectors live in their own ``vectors.sqlite``
    next to ``index.sqlite``; ``backfill()`` regenerates everything
    from the markdown-backed index.  Deleting the file is safe.
  - **no numpy** — the phone install is lean; 768-dim dot products in
    pure python over a few thousand turns is single-digit ms.

Wiring (see main_v2._build_gateway):

    store = Store()
    store.semantic = SemanticIndex(store.base_dir, ollama_url=OLLAMA_URL)
    store.on_append = store.semantic.embed_turn_bg   # write-time embed

``memory_layer.recall`` looks for ``store.semantic`` and blends it in.
"""
from __future__ import annotations

import array
import json
import logging
import math
import os
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

# Optional: the scan is a matmul and numpy does it ~60x faster. Absent
# numpy we fall back to the pure-python dot loop below, which is correct
# but only usable on a small index. See _scan_* for the measurement.
try:
    import numpy as _np
except Exception:  # noqa: BLE001
    _np = None

EMBED_MODEL = "nomic-embed-text"


def _search_timeout_default() -> float:
    """Budget for the query embed in :meth:`SemanticIndex.search`.

    1.5 s, not the original 0.6 s. See the docstring on ``search`` for the
    measurement: the embed is bimodal (median 104 ms, but a ~1187 ms slow
    mode caused by embedder eviction under OLLAMA_MAX_LOADED_MODELS=1), and
    600 ms silently dropped the vector arm on 21–57% of queries. A bad
    value here degrades recall invisibly, so a malformed override falls
    back to the default loudly rather than becoming 0 and disabling the
    arm entirely.
    """
    raw = os.environ.get("ZARA_SEM_SEARCH_TIMEOUT")
    if not raw:
        return 1.5
    try:
        v = float(raw)
    except (TypeError, ValueError):
        logger.warning("semantic: bad ZARA_SEM_SEARCH_TIMEOUT %r, using 1.5",
                       raw)
        return 1.5
    if not (0.05 <= v <= 30.0):
        logger.warning("semantic: ZARA_SEM_SEARCH_TIMEOUT %s out of range "
                       "[0.05, 30], using 1.5", v)
        return 1.5
    return v


SEARCH_TIMEOUT = _search_timeout_default()


# ---------------------------------------------------------------------------
# ollama embedding call
# ---------------------------------------------------------------------------

def _embed_base_url(ollama_url: str) -> str:
    """OLLAMA_URL in config is the full chat URL (…/api/chat) — same
    gotcha that broke consolidation.  Accept either shape and return
    the /api/embed endpoint."""
    base = (ollama_url or "http://localhost:11434").rstrip("/")
    if base.endswith("/api/chat"):
        base = base[: -len("/api/chat")]
    return base + "/api/embed"


def embed_texts(
    texts: list[str],
    *,
    ollama_url: str,
    model: str = EMBED_MODEL,
    timeout: float = 30.0,
) -> list[list[float]]:
    """Embed a batch of texts via Ollama. Raises on any failure —
    callers decide whether that's fatal (backfill) or shrug (recall)."""
    if not texts:
        return []
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = Request(_embed_base_url(ollama_url), data=payload,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    embs = data.get("embeddings") or []
    if len(embs) != len(texts):
        raise ValueError(f"embed: got {len(embs)} vectors for {len(texts)} texts")
    return embs


# ---------------------------------------------------------------------------
# vector helpers (pure python — no numpy on the phone)
# ---------------------------------------------------------------------------

def _normalize(vec: list[float]) -> array.array:
    a = array.array("f", vec)
    n = math.sqrt(sum(x * x for x in a))
    if n > 0:
        for i in range(len(a)):
            a[i] /= n
    return a


def _dot(a: array.array, b: array.array) -> float:
    # both pre-normalized → dot == cosine
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# the index
# ---------------------------------------------------------------------------

class SemanticIndex:
    """Per-turn embedding store in ``<base>/vectors.sqlite``.

    Vectors are L2-normalized float32 blobs keyed on the same
    ``(day, ts_iso, role)`` triple as the turns index, so a semantic
    hit can be joined back to its full content.
    """

    def __init__(
        self,
        base_dir: Path | str,
        *,
        ollama_url: str,
        model: str = EMBED_MODEL,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    ) -> None:
        self._base = Path(base_dir)
        self._ollama_url = ollama_url
        self._model = model
        # injectable for tests (fake embedder, no ollama needed)
        self._embed = embed_fn or (lambda texts, timeout=30.0: embed_texts(
            texts, ollama_url=self._ollama_url, model=self._model,
            timeout=timeout))
        self._lock = threading.Lock()
        # Cached (keys, matrix) for the numpy scan; invalidated on write.
        self._cache: Optional[tuple] = None
        # Query-embed cache. Ollama does not cache embeds -- re-embedding a
        # byte-identical query measured 72ms, the same as a cold one -- and
        # recall re-embeds the user's text on every turn, so a follow-up that
        # repeats a phrase pays the full price again. Small, bounded, and it
        # turns the worst case (a ~1.2s reload, see search()) into a hit.
        self._qcache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._qcache_max = 256
        self._conn = sqlite3.connect(str(self._base / "vectors.sqlite"),
                                     check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS turn_vecs (
                    day TEXT NOT NULL,
                    ts_iso TEXT NOT NULL,
                    role TEXT NOT NULL,
                    vec BLOB NOT NULL,
                    PRIMARY KEY (day, ts_iso, role)
                )
            """)
            self._conn.commit()

    # ── writes ────────────────────────────────────────────────────────────

    def add(self, day: str, ts_iso: str, role: str, content: str,
            *, timeout: float = 30.0) -> bool:
        """Embed one turn and store its vector. Returns False (and
        logs) on failure — never raises."""
        try:
            vec = self._embed([content], timeout=timeout)[0]
        except Exception as e:  # noqa: BLE001
            logger.warning("semantic: embed failed (%s)", e)
            return False
        blob = _normalize(vec).tobytes()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO turn_vecs (day, ts_iso, role, vec)"
                " VALUES (?,?,?,?)", (day, ts_iso, role, blob))
            self._conn.commit()
            self._cache = None
        return True

    def embed_turn_bg(self, day: str, ts_iso: str, role: str,
                      content: str) -> None:
        """Fire-and-forget write-time embed — Store.on_append hook.
        The reply path must never wait on the embedding model."""
        t = threading.Thread(
            target=self.add, args=(day, ts_iso, role, content),
            daemon=True, name="semantic-embed")
        t.start()

    def backfill(self, store, *, batch: int = 16, limit: int = 0) -> dict:
        """Embed every indexed turn that has no vector yet. Reads
        content from the store's FTS table (falls back to preview).
        Returns ``{"embedded": n, "failed": n, "skipped": n}``."""
        done = 0
        failed = 0
        keys: list[tuple[str, str, str]] = []
        with self._lock:
            have = {tuple(r) for r in self._conn.execute(
                "SELECT day, ts_iso, role FROM turn_vecs")}
        for e in store.iter_entries():
            k = (e.day, e.ts_iso, e.role)
            if k in have:
                continue
            keys.append(k)
            if limit and len(keys) >= limit:
                break
        for i in range(0, len(keys), batch):
            chunk = keys[i:i + batch]
            texts = [store.get_content(*k) or "" for k in chunk]
            pairs = [(k, t) for k, t in zip(chunk, texts) if t.strip()]
            if not pairs:
                continue
            try:
                vecs = self._embed([t for _, t in pairs], timeout=120.0)
            except Exception as e:  # noqa: BLE001
                logger.warning("semantic backfill: batch failed (%s)", e)
                failed += len(pairs)
                continue
            with self._lock:
                for (k, _), v in zip(pairs, vecs):
                    self._conn.execute(
                        "INSERT OR REPLACE INTO turn_vecs"
                        " (day, ts_iso, role, vec) VALUES (?,?,?,?)",
                        (*k, _normalize(v).tobytes()))
                self._conn.commit()
                self._cache = None
            done += len(pairs)
        return {"embedded": done, "failed": failed,
                "skipped": len(have)}

    # ── search ────────────────────────────────────────────────────────────

    def search(
        self, query: str, *, limit: int = 10,
        timeout: float = SEARCH_TIMEOUT,
        min_cos: float = 0.45,
    ) -> list[tuple[str, str, str, float]]:
        """Return ``[(day, ts_iso, role, cosine)]`` best-first.

        The query embed has a bounded timeout — if the model is cold or
        slow, we return [] and recall stays keyword-only for this turn.
        The scan is one matrix-vector product. That comment used to read
        "a few thousand 768-dim dots is ~ms in pure python"; measured on
        the Pi against the real index on 2026-08-18 it was **866 ms** for
        12,612 vectors, against a 600 ms budget — so the scan, not the
        model, is what made semantic recall unaffordable and got
        ZARA_SEMANTIC_MEMORY switched off. (The embed call is 68 ms.)
        numpy does the same work in single-digit ms.

        The 600 ms budget then became the next silent failure. Measured
        uncensored on 2026-08-21 the embed is **bimodal**: 52 of 60 calls
        at a median of 104 ms, and 8 at a median of **1187 ms**, with a
        435 ms empty gap between the clusters. The slow mode is a model
        reload — ``OLLAMA_MAX_LOADED_MODELS=1`` (deliberate: without it
        three pinned models filled 12.8 G of 15 G and prompt eval fell
        26.9 → 9.3 tok/s) means any other local model evicts the embedder.
        So the reload cannot be prevented here and must be survived.

        At 600 ms the vector arm was silently absent on **21–57%** of
        queries across repeated runs — the rate swings with load, which is
        itself the argument against a budget sitting inside the tail. Every
        fusion measurement taken before this was found had been made with
        one arm missing part of the time. The recall cost of that dropout
        measured 1.2–7.5 points on paraphrase queries depending on load;
        the dropout rate is the stable number, not the point estimate.

        1.5 s captures 95% of calls (p50 is unchanged at ~108 ms, so the
        typical turn pays nothing) while still bounding the worst case
        well inside a chat reply. Overridable via ZARA_SEM_SEARCH_TIMEOUT.

        The matrix is cached in memory and rebuilt only after a write.
        At 768 dims that is ~4 MB per 1000 vectors.
        """
        qvec = None
        ck = (query or "").strip()
        if ck:
            with self._lock:
                hit = self._qcache.get(ck)
                if hit is not None:
                    self._qcache.move_to_end(ck)
                    qvec = hit
        if qvec is None:
            try:
                qvec = self._embed([query], timeout=timeout)[0]
            except Exception:  # noqa: BLE001
                return []
            if ck:
                with self._lock:
                    self._qcache[ck] = qvec
                    while len(self._qcache) > self._qcache_max:
                        self._qcache.popitem(last=False)
        q = _normalize(qvec)
        if _np is not None:
            hits = self._scan_numpy(q, min_cos=min_cos)
        else:
            hits = self._scan_python(q, min_cos=min_cos)
        hits.sort(key=lambda x: x[3], reverse=True)
        return hits[:limit]

    def _load_matrix(self):
        """(keys, NxD float32 matrix) for every stored vector, cached."""
        with self._lock:
            if self._cache is not None:
                return self._cache
            rows = self._conn.execute(
                "SELECT day, ts_iso, role, vec FROM turn_vecs").fetchall()
        keys: list[tuple[str, str, str]] = []
        blobs: list[bytes] = []
        dim = None
        for day, ts_iso, role, blob in rows:
            d = len(blob) // 4
            if dim is None:
                dim = d
            elif d != dim:
                continue          # a stale row from another embed model
            keys.append((day, ts_iso, role))
            blobs.append(blob)
        if not keys:
            cache = ([], None)
        else:
            mat = _np.frombuffer(b"".join(blobs), dtype=_np.float32)
            cache = (keys, mat.reshape(len(keys), dim))
        with self._lock:
            self._cache = cache
        return cache

    def _scan_numpy(self, q, *, min_cos: float):
        keys, mat = self._load_matrix()
        if mat is None or mat.shape[1] != len(q):
            return []
        sims = mat @ _np.asarray(q, dtype=_np.float32)
        idx = _np.nonzero(sims >= min_cos)[0]
        return [(keys[i][0], keys[i][1], keys[i][2], float(sims[i]))
                for i in idx]

    def _scan_python(self, q, *, min_cos: float):
        """numpy-free fallback. Correct, but see the timing note above."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT day, ts_iso, role, vec FROM turn_vecs").fetchall()
        scored: list[tuple[str, str, str, float]] = []
        for day, ts_iso, role, blob in rows:
            v = array.array("f")
            v.frombytes(blob)
            if len(v) != len(q):
                continue
            cos = _dot(q, v)
            if cos >= min_cos:
                scored.append((day, ts_iso, role, cos))
        return scored

    def count(self) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM turn_vecs").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
