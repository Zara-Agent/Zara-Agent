"""tests/test_semantic_scan.py — the vectorised cosine scan.

SemanticIndex.search used a pure-python dot loop whose docstring claimed
"a few thousand 768-dim dots is ~ms". Measured against the real index on
2026-08-18 it was 866 ms for 12,612 vectors — which is why semantic recall
was switched off as "too slow" and blamed on the embedding model (68 ms).

These tests pin the two things that matter: the numpy path agrees with the
python path exactly, and the cache cannot go stale after a write.
"""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.semantic import SemanticIndex, _normalize  # noqa: E402
import memory_layer.semantic as _sem  # noqa: E402


DIM = 16


def _fake_embed(seedmap):
    """Deterministic fake embedder: text -> a fixed vector."""
    def embed(texts, timeout=30.0):
        out = []
        for t in texts:
            if t in seedmap:
                out.append(list(seedmap[t]))
            else:
                h = abs(hash(t))
                out.append([((h >> i) & 0xFF) / 255.0 for i in range(DIM)])
        return out
    return embed


def _index(seedmap=None):
    d = tempfile.mkdtemp()
    return SemanticIndex(d, ollama_url="", embed_fn=_fake_embed(seedmap or {}))


def _unit(*vals):
    v = list(vals) + [0.0] * (DIM - len(vals))
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def test_numpy_is_available_here():
    """If this fails the suite below only proves the fallback works."""
    assert _sem._np is not None, "numpy missing; only _scan_python is covered"


def test_search_finds_the_nearest_vector():
    a, b = _unit(1.0, 0.0), _unit(0.0, 1.0)
    idx = _index({"A": a, "B": b, "q": a})
    idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "A")
    idx.add("2026-08-02", "2026-08-02T10:00:00", "user", "B")
    hits = idx.search("q", limit=1, min_cos=0.4)
    assert hits and hits[0][0] == "2026-08-01", hits


def test_numpy_and_python_scans_agree():
    # +1 so no seed is the zero vector (which _unit cannot normalise)
    seed = {f"t{i}": _unit(*[(((i * j) % 7) + 1) / 8.0 for j in range(1, 6)])
            for i in range(40)}
    seed["q"] = _unit(0.3, 0.5, 0.2, 0.1, 0.4)
    idx = _index(seed)
    for i in range(40):
        idx.add("2026-08-01", f"2026-08-01T10:00:{i:02d}", "user", f"t{i}")
    q = _normalize(seed["q"])
    npy = sorted(idx._scan_numpy(q, min_cos=0.0), key=lambda x: -x[3])
    pyt = sorted(idx._scan_python(q, min_cos=0.0), key=lambda x: -x[3])
    assert [x[:3] for x in npy] == [x[:3] for x in pyt]
    for a, b in zip(npy, pyt):
        assert abs(a[3] - b[3]) < 1e-5, (a, b)


def test_min_cos_filters_both_paths():
    a, b = _unit(1.0, 0.0), _unit(0.0, 1.0)
    idx = _index({"A": a, "B": b, "q": a})
    idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "A")
    idx.add("2026-08-02", "2026-08-02T10:00:00", "user", "B")
    q = _normalize(a)
    assert len(idx._scan_numpy(q, min_cos=0.9)) == 1
    assert len(idx._scan_python(q, min_cos=0.9)) == 1


def test_cache_is_invalidated_by_add():
    """A stale matrix would make new turns permanently unrecallable."""
    a, b = _unit(1.0, 0.0), _unit(0.0, 1.0)
    idx = _index({"A": a, "B": b, "q": b})
    idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "A")
    assert len(idx.search("q", limit=10, min_cos=0.0)) == 1
    idx.add("2026-08-02", "2026-08-02T10:00:00", "user", "B")   # after a scan
    hits = idx.search("q", limit=10, min_cos=0.0)
    assert len(hits) == 2, f"cache went stale: {hits}"
    assert hits[0][0] == "2026-08-02"


def test_cache_is_reused_between_searches():
    idx = _index()
    idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "A")
    idx.search("q", limit=1, min_cos=0.0)
    first = idx._cache
    idx.search("q", limit=1, min_cos=0.0)
    assert idx._cache is first, "matrix rebuilt with no intervening write"


def test_empty_index_returns_nothing():
    assert _index().search("q", limit=5) == []


def test_dimension_mismatch_is_skipped_not_fatal():
    """A leftover row from a different embed model must not crash search."""
    idx = _index()
    idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "A")
    with idx._lock:
        idx._conn.execute(
            "INSERT OR REPLACE INTO turn_vecs (day, ts_iso, role, vec)"
            " VALUES (?,?,?,?)",
            ("2026-08-02", "2026-08-02T10:00:00", "user", b"\x00" * 8))
        idx._conn.commit()
        idx._cache = None
    hits = idx.search("q", limit=5, min_cos=0.0)
    assert len(hits) == 1 and hits[0][0] == "2026-08-01"


def test_embed_failure_returns_empty_not_raise():
    def boom(texts, timeout=30.0):
        raise RuntimeError("model missing")
    idx = SemanticIndex(tempfile.mkdtemp(), ollama_url="", embed_fn=boom)
    assert idx.search("q") == []


def test_add_failure_returns_false_not_raise():
    def boom(texts, timeout=30.0):
        raise RuntimeError("model missing")
    idx = SemanticIndex(tempfile.mkdtemp(), ollama_url="", embed_fn=boom)
    assert idx.add("2026-08-01", "2026-08-01T10:00:00", "user", "x") is False


def test_limit_is_respected():
    idx = _index()
    for i in range(10):
        idx.add("2026-08-01", f"2026-08-01T10:00:{i:02d}", "user", f"t{i}")
    assert len(idx.search("q", limit=3, min_cos=0.0)) == 3


def test_results_are_sorted_best_first():
    idx = _index()
    for i in range(10):
        idx.add("2026-08-01", f"2026-08-01T10:00:{i:02d}", "user", f"t{i}")
    hits = idx.search("q", limit=10, min_cos=0.0)
    assert hits == sorted(hits, key=lambda x: -x[3])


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
