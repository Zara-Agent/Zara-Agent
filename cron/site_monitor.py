"""cron/site_monitor.py — probe known content sites; announce up/down/added.

A single polling cron job (registered as the 14th default in
``cron/jobs.py``) that:

    1. Probes every site in :data:`_SITES` via :func:`_probe_http_ok`
       (the same async-friendly probe pattern used in ``proactive.py``).
    2. Compares results to the last-known state in
       ``~/.agent_data/site_monitor.json`` (atomic tmp+replace write,
       same as ``tools/anime_alerts._save``).
    3. Computes transitions: ``down``, ``recovered``, ``added`` (a
       previously-unknown name appeared in _SITES), ``removed`` (a
       previously-known name is no longer in _SITES).
    4. Sends ONE Telegram message per change via the injected
       ``cron.reminders.telethon_client`` (or ``proactive.telethon_client``
       as fallback) so Owner learns about it without polling.
    5. Appends each change to ``state.recent_changes`` (rolling, 50-entry
       cap) so ``core/briefing._site_monitor_lines`` can render a delta
       since the last briefing.

The cron callable ``tick()`` returns a short status string for the runs
log (``"sites: ok=N down=N added=N removed=N"``); it never raises, so a
bad network cannot break the cron runner.

Why one job, not many
---------------------
Like :mod:`cron.reminders`, the ``Job`` callable takes no args, so a
single per-site poll is the natural shape. Each tick takes <2s on the Pi
with the 5-site seed list (sequential probes with a 10s timeout).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# seed sites
# ---------------------------------------------------------------------------
# Probed in order. The `url` should be cheap (HEAD or a small GET) — we
# only care about HTTP status, not the body. MangaDex API supports a
# tiny limit=1 query; the reader site doesn't, so we just GET the home.
# AniList uses graphql.anilist.co (small public introspection OK).

# `method`/`json` are optional; GET with no body is the default. AniList is
# a GraphQL endpoint: a GET returns 404 forever, which had it permanently
# and falsely reported as "down" (state file showed last_ok=0.0 since the
# very first tick). It needs a POST with a query body.
_SITES: list[dict] = [
    {"name": "MangaDex API",    "url": "https://api.mangadex.org/manga?limit=1"},
    {"name": "MangaDex reader", "url": "https://mangadex.org/"},
    {"name": "MangaUpdates",    "url": "https://api.mangaupdates.com/v1"},
    {"name": "TrendShift",      "url": "https://trendshift.io/"},
    # AniList removed 2026-09-10: graphql.anilist.co returns HTTP 403 to
    # BOTH GET and POST from this host (IP/UA blocked at their edge), so it
    # can never pass a probe. Keeping it only produced a permanent false
    # "down" in the briefing plus a 403 log line every 30 min. Re-add if
    # their edge stops blocking us.
]


# ---------------------------------------------------------------------------
# state file
# ---------------------------------------------------------------------------

_MAX_RECENT_CHANGES = 50          # rolling cap on state.recent_changes
_PROBE_TIMEOUT_S = 10.0
_PROBE_ATTEMPTS = 2                # one retry on a transient blip


def _path() -> Path:
    base = os.environ.get("AGENT_DATA_DIR") or str(Path.home() / ".agent_data")
    return Path(base) / "site_monitor.json"


def _load_state() -> dict:
    """Return the persisted state, or a fresh empty one. Never raises."""
    p = _path()
    empty = {"sites": [], "known_sites": [], "recent_changes": [],
             "last_briefing_at": 0.0}
    if not p.exists():
        return empty
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        # Forward-compat: fill in any missing keys.
        for k, v in empty.items():
            d.setdefault(k, v)
        return d
    except Exception as e:  # noqa: BLE001
        logger.warning("site_monitor: unreadable state (%s); starting empty", e)
        return empty


def _save_state(state: dict) -> bool:
    """Atomic tmp+replace, same pattern as tools/anime_alerts._save.

    Returns True on success. Never raises: tick() advertises that a bad
    network (or here, a bad disk) cannot break the cron runner, and this
    box does throw real disk I/O errors — the portfolio backfill hits
    sqlite3.OperationalError on the same filesystem."""
    try:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(p)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("site_monitor: could not persist state: %s", e)
        return False


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------
# Off-loop via asyncio.to_thread — bare ``requests.get`` on the cron
# runner's event-loop thread has been measured to fail instantly (~1ms)
# while to_thread succeeds. Same gotcha that bit proactive.py.

# Default headers for probes — some sites (e.g. trendshift.io) block
# requests without a User-Agent, returning 403. This matches what
# tools/trendshift.py uses for its fetches.
_DEFAULT_PROBE_HEADERS = {
    "User-Agent": "zara-agent/1.0 (personal assistant)",
    "Accept": "text/html,application/json",
}


async def _probe_http_ok(url: str, *, timeout: float = _PROBE_TIMEOUT_S,
                         attempts: int = _PROBE_ATTEMPTS,
                         method: str = "GET",
                         json_body: dict | None = None) -> bool:
    """Return True iff the URL returned HTTP 2xx within `timeout`. Retries
    transient failures up to `attempts` times. Never raises.

    `method`/`json_body` exist for endpoints that reject a bare GET —
    graphql.anilist.co answers 404 to GET and 200 to a POSTed query."""
    import requests
    last = "no attempt"
    for i in range(attempts):
        try:
            if method.upper() == "POST":
                r = await asyncio.to_thread(
                    lambda: requests.post(url, json=json_body, timeout=timeout, headers=_DEFAULT_PROBE_HEADERS))
            else:
                r = await asyncio.to_thread(requests.get, url, timeout=timeout, headers=_DEFAULT_PROBE_HEADERS)
            if 200 <= r.status_code < 300:
                return True
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        if i + 1 < attempts:
            await asyncio.sleep(1.5)
    logger.warning("site_monitor: probe failed: %s (%s) after %d tries",
                   url, last, attempts)
    return False


# ---------------------------------------------------------------------------
# delivery
# ---------------------------------------------------------------------------

def _get_telethon_client():
    """Same pattern as cron.morning._get_client — try the injected one
    first, fall back to the module-global ``proactive.telethon_client``.
    Returns None if neither is wired (the tick still updates state)."""
    try:
        from cron import reminders as _rem
        c = getattr(_rem, "telethon_client", None)
        if c is not None:
            return c
    except Exception:
        pass
    try:
        import proactive
        return getattr(proactive, "telethon_client", None)
    except Exception:
        return None


async def _send(client, text: str) -> None:
    """Best-effort Telegram send to the first allowed chat. Never raises."""
    if client is None:
        return
    try:
        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0]
    except Exception:
        return
    try:
        await client.send_message(int(chat_id), text)
    except Exception as e:  # noqa: BLE001
        logger.warning("site_monitor: send failed: %s", e)


# ---------------------------------------------------------------------------
# tick (the cron callable)
# ---------------------------------------------------------------------------

async def tick() -> str:
    """Probe every known site, compute up/down/added/removed transitions,
    send one Telegram message per change, persist state. Returns a short
    status string for the cron runs log."""
    state = _load_state()
    prev_status = {s["name"]: s.get("status") for s in state["sites"]}
    prev_known = set(state.get("known_sites") or [])
    new_known = {s["name"] for s in _SITES}

    added_names = sorted(new_known - prev_known)
    removed_names = sorted(prev_known - new_known)

    new_sites: list[dict] = []
    ok_count = 0
    down_count = 0
    client = _get_telethon_client()

    for site in _SITES:
        up = await _probe_http_ok(site["url"],
                                  method=site.get("method", "GET"),
                                  json_body=site.get("json"))
        status = "ok" if up else "down"
        if up:
            ok_count += 1
        else:
            down_count += 1

        prev = prev_status.get(site["name"])
        entry = {
            "name": site["name"],
            "url": site["url"],
            "status": status,
            "last_ok": time.time() if up else
                next((s.get("last_ok", 0.0) for s in state["sites"]
                      if s["name"] == site["name"]), 0.0),
            "last_check": time.time(),
        }
        new_sites.append(entry)

        # Transition detection — only fires on EDGE changes, not steady
        # state. Keeps the Telegram channel quiet when nothing changed.
        if prev is not None and prev != status:
            kind = "recovered" if status == "ok" else "down"
            text = f"📡 {site['name']} {kind} ({site['url']})"
            await _send(client, text)
            state.setdefault("recent_changes", []).append({
                "ts": time.time(),
                "site": site["name"],
                "kind": kind,
                "url": site["url"],
            })

    # New site added to _SITES.
    #
    # `first_run` guards the cold-start case: with no prior state every
    # site looks brand new, so a fresh install — or a state file that went
    # missing or unparseable, which _load_state silently recovers from by
    # returning an empty dict — would fire one "new site added" message per
    # seed entry. Record them so the briefing can still show the initial
    # list, but don't page Owner about sites he never saw us add.
    first_run = not prev_known
    for name in added_names:
        site = next((s for s in _SITES if s["name"] == name), None)
        if not site:
            continue
        if not first_run:
            await _send(
                client,
                f"📡 new site added to monitor list: {name} ({site['url']})")
        state.setdefault("recent_changes", []).append({
            "ts": time.time(),
            "site": name,
            "kind": "added",
            "url": site["url"],
        })
    if first_run and added_names:
        logger.info("site_monitor: first run — seeded %d sites, no alerts sent",
                    len(added_names))

    # Site removed from _SITES (we don't tell Owner "removed" — only the
    # monitor list shape changed, which is our concern, not his)
    # Skipped intentionally — would be noise.

    # Cap the rolling change log
    state["recent_changes"] = state["recent_changes"][-_MAX_RECENT_CHANGES:]
    state["sites"] = new_sites
    state["known_sites"] = sorted(new_known)
    _save_state(state)

    return (f"sites: ok={ok_count} down={down_count} "
            f"added={len(added_names)} removed={len(removed_names)}")