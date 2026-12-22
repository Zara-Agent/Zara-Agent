"""test_briefing_snapshot.py — the two morning-briefing surfaces must render
the SAME content, and the read path must not re-consume the jobs/feeds.

Root cause this pins down (2026-08-25): Telegram (08:30) and Discord (08:00)
both call core/briefing.compose_briefing, which calls shared_sections() ->
_jobs()/_feed() -> job_pipeline.shortlist / feed_digest.digest. Both mark rows
`shown=1` as a side effect. Discord ran first and ate the top-3 jobs + the
news/deal feeds; Telegram's later run got the NEXT 3 jobs and empty feeds, so
the two briefings disagreed on jobs, headlines, deals and site-status.

Fix: a per-day JSON snapshot built by whichever surface runs first; the other
reads it verbatim (no re-marking, no re-querying). These tests enforce:
  1. build marks the top-3 jobs + feed items shown; read does NOT mark more.
  2. read returns the SAME rendered sections as the build (the actual fix).
  3. a stale (yesterday) snapshot is ignored -> today rebuilds.
  4. a corrupt snapshot file is ignored -> rebuilds.
"""
import os
import sys
import asyncio
import json
import time
import sqlite3

# MUST be set before core.config is imported (it does os.makedirs at import
# time; without this it tries /data and PermissionErrors outside the service
# env — see memory zara-pi-env-gaps).
_DATA = "/tmp/zara_test_data"
os.environ["AGENT_DATA_DIR"] = _DATA  # direct assignment, not setdefault
os.makedirs(_DATA, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.briefing as B          # noqa: E402
import core.job_pipeline as JP     # noqa: E402
import core.feed_digest as FD       # noqa: E402

_JOBS_DB = os.path.join(_DATA, "test_jobs.db")
_FEED_DB = os.path.join(_DATA, "test_feed.db")


def _seed_jobs(n=5):
    if os.path.exists(_JOBS_DB):
        os.remove(_JOBS_DB)
    c = sqlite3.connect(_JOBS_DB)
    c.execute("""CREATE TABLE jobs (
        id TEXT PRIMARY KEY, title TEXT, company TEXT, url TEXT, location TEXT,
        source TEXT, tags TEXT, score REAL, ts REAL, shown INTEGER DEFAULT 0)""")
    for i in range(n):
        c.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,0)",
            (f"j{i}", f"Role{i}", f"Co{i}", f"http://x/{i}", "Mumbai",
             "test", "[]", 20.0 - i, time.time()))
    c.commit(); c.close()


def _seed_feed(n=3, kind="news"):
    if os.path.exists(_FEED_DB):
        os.remove(_FEED_DB)
    c = sqlite3.connect(_FEED_DB)
    c.execute("""CREATE TABLE feed_items (
        id TEXT PRIMARY KEY, kind TEXT, title TEXT, url TEXT, source TEXT,
        ts REAL, shown INTEGER DEFAULT 0)""")
    for i in range(n):
        c.execute(
            "INSERT INTO feed_items VALUES (?,?,?,?,?,?,0)",
            (f"{kind}{i}", kind, f"Headline{i}", f"http://n/{i}", "tc",
             time.time()))
    c.commit(); c.close()


def _shown_jobs():
    c = sqlite3.connect(_JOBS_DB)
    n = c.execute("SELECT COUNT(*) FROM jobs WHERE shown=1").fetchone()[0]
    c.close(); return n


def _shown_feed():
    c = sqlite3.connect(_FEED_DB)
    n = c.execute("SELECT COUNT(*) FROM feed_items WHERE shown=1").fetchone()[0]
    c.close(); return n


def _clear_snapshots():
    import glob
    for f in glob.glob(os.path.join(_DATA, "briefing_snapshot_*.json*")):
        os.remove(f)


def _render(sec):
    """Render sections the way a surface does, so list-vs-tuple from JSON
    round-trip doesn't make the equality lie."""
    return "\n\n".join(f"{t}:\n{b}" for t, b in sec)


def _patch_data(monkeypatch):
    """Stub networky leaf data; keep shared_sections REAL so the job/feed
    marking behaviour under test is the live code path."""
    monkeypatch.setattr(B, "weather_line", lambda: "TestCity · 25°C now")
    monkeypatch.setattr(B, "_tasks_lines", lambda: ["task A"])
    monkeypatch.setattr(B, "todays_reminders", lambda: [])
    monkeypatch.setattr(B, "overnight_results", lambda: [])
    monkeypatch.setattr(B, "calendar_today", lambda: "")
    monkeypatch.setattr(B, "github_summary", lambda: "")

    async def _no_news(gateway=None):
        return ""

    monkeypatch.setattr(B, "_ai_news_bullets", _no_news)
    monkeypatch.setattr(B, "rephrase_intro", lambda raw: "[intro]")
    # point the real job/feed DBs at temp files
    monkeypatch.setattr(JP, "_db_path", lambda: _JOBS_DB)
    monkeypatch.setattr(FD, "_db_path", lambda: _FEED_DB)


def _jobs_blob(sec):
    return "\n".join(b for t, b in sec if "job matches" in t.lower())


def test_build_marks_read_does_not_remark(monkeypatch):
    _clear_snapshots(); _seed_jobs(5); _seed_feed(3)
    _patch_data(monkeypatch)

    # Discord runs first (08:00) — builds the snapshot, consumes the top-3.
    _, sec_d = asyncio.run(B.compose_briefing_cached(surface="discord"))
    assert _shown_jobs() == 3, "build marks exactly 3 jobs"
    assert _shown_feed() == 3, "build marks the news feed items shown"

    # Telegram runs second (08:30) — reads the snapshot, must NOT re-mark.
    _, sec_t = asyncio.run(B.compose_briefing_cached(surface="telegram"))
    assert _render(sec_t) == _render(sec_d), (
        "read returned different sections than the build — the two briefings "
        "would disagree again")
    assert _shown_jobs() == 3, "read marked more jobs — consumed the next batch"
    assert _shown_feed() == 3, "read marked more feed items"

    # the top-3 jobs (Role0/1/2) are on BOTH, not the next-3 (Role3/4)
    assert "Role0" in _jobs_blob(sec_d) and "Role2" in _jobs_blob(sec_d)
    assert "Role3" not in _jobs_blob(sec_d)
    assert "Role0" in _jobs_blob(sec_t) and "Role3" not in _jobs_blob(sec_t)

    # headlines present on BOTH — without the snapshot Telegram's read would
    # have called _feed again and gotten an empty section.
    hl_d = [b for t, b in sec_d if "Headlines" in t]
    hl_t = [b for t, b in sec_t if "Headlines" in t]
    assert hl_d and "Headline0" in hl_d[0] and "Headline2" in hl_d[0]
    assert hl_t and "Headline0" in hl_t[0], (
        "Telegram lost the headlines section — snapshot read is broken")


def test_stale_snapshot_is_ignored(monkeypatch):
    _seed_jobs(5); _seed_feed(3)
    _patch_data(monkeypatch)
    _clear_snapshots()
    import datetime as _dt
    yday = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
    stale = {"date": yday, "weather": "OLD WEATHER",
             "sections": [("Stale", "old")]}
    p = B._snapshot_path(yday)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stale), encoding="utf-8")

    _, sec = asyncio.run(B.compose_briefing_cached(surface="discord"))
    assert ("Stale", "old") not in sec, "stale yesterday snapshot was used"
    assert "Role0" in _jobs_blob(sec), "today rebuilt fresh"


def test_corrupt_snapshot_rebuilds(monkeypatch):
    _seed_jobs(5); _seed_feed(3)
    _patch_data(monkeypatch)
    _clear_snapshots()
    import datetime as _dt
    today = _dt.date.today().isoformat()
    p = B._snapshot_path(today)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not valid json", encoding="utf-8")

    _, sec = asyncio.run(B.compose_briefing_cached(surface="discord"))
    assert "Role0" in _jobs_blob(sec), "corrupt snapshot did not rebuild"


def test_compose_briefing_wrapper_still_works(monkeypatch):
    """The non-cached wrapper (manual/relief path) still composes one-shot."""
    _seed_jobs(5); _seed_feed(3)
    _patch_data(monkeypatch)
    _clear_snapshots()
    intro, sec = asyncio.run(B.compose_briefing(surface="default"))
    assert intro == "[intro]"
    assert "Role0" in _jobs_blob(sec)
    # wrapper does NOT write a snapshot
    import datetime as _dt
    assert not B._snapshot_path(_dt.date.today().isoformat()).exists(), (
        "wrapper should not persist a snapshot")