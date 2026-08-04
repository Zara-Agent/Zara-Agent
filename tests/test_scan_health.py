"""tests/test_scan_health.py — tell a dead scraper from a quiet board.

jobs.ts is written on INSERT only, so MAX(ts) means "when did something NEW
appear", not "when did this run". On 2026-08-05 that made four healthy
sources look DEAD — remotive was running fine and correctly reporting
added=0, duplicates=8. The scans table records every run whatever it
produced; scan_health reports both timings side by side.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tempfile  # noqa: E402
from core import job_pipeline as jp  # noqa: E402


def _isolate():
    d = tempfile.mkdtemp()
    jp._db_path = lambda: Path(d) / "jobs.db"
    return d


def _job(i, source="remotive"):
    return {"id": f"{source}-{i}", "title": "Python Developer",
            "company": "Acme", "url": f"https://x/{source}/{i}",
            "location": "Remote", "source": source, "tags": []}


def test_scan_is_recorded_on_a_normal_ingest():
    _isolate()
    jp.ingest([_job(1), _job(2)])
    h = {r["source"]: r for r in jp.scan_health()}
    assert "remotive" in h, h
    assert h["remotive"]["last_scan_h"] is not None
    assert h["remotive"]["last_received"] == 2, h["remotive"]


def test_all_duplicates_still_counts_as_a_scan():
    """THE case: added=0 must NOT look like a dead scraper."""
    _isolate()
    jp.ingest([_job(1), _job(2)])
    res = jp.ingest([_job(1), _job(2)])          # same jobs again
    assert res == {"added": 0, "duplicates": 2}, res
    r = {x["source"]: x for x in jp.scan_health()}["remotive"]
    assert r["last_scan_h"] < 0.1, r            # it ran just now
    assert r["stale"] is False, r               # ...so it is NOT stale


def test_empty_post_with_source_hint_is_recorded():
    """A scraper returning nothing is the real failure — it must be visible."""
    _isolate()
    jp.ingest([], source="naukri")
    r = {x["source"]: x for x in jp.scan_health()}["naukri"]
    assert r["last_received"] == 0, r
    assert r["last_new_h"] is None, r           # never added anything
    assert r["stale"] is False, r               # but it DID run


def test_no_scan_record_is_unknown_not_broken():
    """The scans table starts empty; pre-existing sources must not all be
    reported BROKEN on day one."""
    _isolate()
    jp.ingest([_job(1)])
    with jp._conn() as c:
        c.execute("DELETE FROM scans")
    r = {x["source"]: x for x in jp.scan_health()}["remotive"]
    assert r["stale"] is None, r
    assert r["last_scan_h"] is None, r


def test_source_that_never_ran_is_stale():
    _isolate()
    jp.ingest([_job(1)])
    # backdate the only scan well past the threshold
    with jp._conn() as c:
        c.execute("UPDATE scans SET ts=?", (time.time() - 30 * 3600,))
    r = {x["source"]: x for x in jp.scan_health(stale_h=12)}["remotive"]
    assert r["stale"] is True, r


def test_per_source_split():
    _isolate()
    jp.ingest([_job(1, "remotive"), _job(2, "hn"), _job(3, "hn")])
    h = {r["source"]: r for r in jp.scan_health()}
    assert h["remotive"]["last_received"] == 1, h["remotive"]
    assert h["hn"]["last_received"] == 2, h["hn"]


def test_ingest_still_returns_the_same_shape():
    """Telemetry must not change the contract n8n depends on."""
    _isolate()
    assert jp.ingest([_job(1)]) == {"added": 1, "duplicates": 0}
    assert jp.ingest([_job(1)]) == {"added": 0, "duplicates": 1}


def test_bad_rows_do_not_break_ingest():
    _isolate()
    res = jp.ingest([_job(1), "not-a-dict", None, {"no": "id or url"}])
    assert res["added"] == 1, res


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
