"""tools/trendshift.py — Zara ↔ TrendShift.io bridge.

TrendShift.io (https://trendshift.io) tracks GitHub repos by *momentum*
— rising stars today, not all-time peaks. Public site, no API key.

    • the homepage lists 25 trending repos a day in 6 language buckets
      (https://trendshift.io/, no auth, no rate-limit)
    • each repo links to its GitHub URL + shows live star growth +
      language + 1-line description
    • the model can either fetch on demand (this skill) or read the
      cached state via cron/site_monitor.py's morning briefing slot

Rollout
-------
Env-gated. `ZARA_TRENDSHIFT=0` (default) returns a one-line disabled
message and skips the network. Set `ZARA_TRENDSHIFT=1` in `~/.agent_env`
+ restart to enable. Mirrors the additive-rollout pattern used by
ZARA_TENCENTDB_MEMORY, ZARA_GATEWAY_PRIMARY, etc.

Env vars
--------
  ZARA_TRENDSHIFT       "0" (default) | "1"
  TRENDSHIFT_URL         default "https://trendshift.io"
  TRENDSHIFT_TIMEOUT     default "15"   — seconds per HTTP request

Skill
-----
  trendshift_trending(language="python"|None, limit=10, since="today"|"week"|"month")
    → returns a JSON list of trending repos shaped per the gateway's
      schema. The model quotes the entries to Owner.

Why one skill, not two
----------------------
A single "trending" surface keeps the long-tail toolset small. The
site_monitor cron tracks up/down for trendshift.io itself in a
different file (`cron/site_monitor.py`) — this skill is the on-demand
read-side only.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# config (mirrors tools/tencentdb_memory.py shape)
# ---------------------------------------------------------------------------

# Public so other modules (gateway.py, tests, cron tick) can introspect
# without re-reading the env. The setter is the env var.
ZARA_TRENDSHIFT = os.environ.get("ZARA_TRENDSHIFT", "0") == "1"
TRENDSHIFT_URL = os.environ.get(
    "TRENDSHIFT_URL", "https://trendshift.io").rstrip("/")
TRENDSHIFT_TIMEOUT = float(os.environ.get("TRENDSHIFT_TIMEOUT", "15"))

# Momentum window -> real site path. The daily list is the homepage; the
# other two are /weekly and /monthly. An earlier version guessed
# "trending" and "trending/monthly" — both 404, so `since=week|month` was
# dead on arrival while the unit tests happily asserted those same wrong
# paths. Re-verify before editing:
#   for p in "" weekly monthly; do
#     curl -s -o /dev/null -w "%{http_code} /$p\n" "https://trendshift.io/$p"
#   done
_SINCE_PATHS = {"today": "", "week": "weekly", "month": "monthly"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _disabled() -> str:
    """One-line error used when the env flag is off."""
    return ("[error] TrendShift.io tracker is OFF (ZARA_TRENDSHIFT=0). "
            "Set ZARA_TRENDSHIFT=1 in ~/.agent_env + restart to enable.")


def _get(path: str, timeout: float | None = None) -> dict:
    """GET a path on trendshift.io. Returns dict on success; on failure
    returns `{"_error": "...", "_status": N}` — never raises (the LLM
    needs a string to read).
    """
    url = f"{TRENDSHIFT_URL}/{path.lstrip('/')}"
    req = Request(url, method="GET", headers={
        "User-Agent": "zara-agent/1.0 (personal assistant)",
        "Accept": "text/html,application/json",
    })
    try:
        with urlopen(req, timeout=timeout or TRENDSHIFT_TIMEOUT) as r:
            raw = r.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            # trendshift.io returns HTML, not JSON — fall through to parser
            return {"_html": raw}
    except HTTPError as e:
        return {"_error": f"HTTP {e.code} {e.reason}", "_status": e.code}
    except URLError as e:
        return {"_error": f"unreachable: {e.reason}", "_status": 0}
    except Exception as e:  # noqa: BLE001
        return {"_error": f"{type(e).__name__}: {e}", "_status": 0}


# --- payload parsing --------------------------------------------------------
# trendshift.io is a Next.js app. The page ships NO trending markup — the
# list is hydrated client-side from an RSC flight payload embedded as a
# series of `self.__next_f.push([1,"<js-string>"])` calls. Scraping the
# rendered HTML for <a href="github.com/..."> anchors (what this module
# did before 2026-08-04) finds exactly two, both footer links belonging to
# the site author, and would hand Owner `liweiyi88/onedump` as "trending".
#
# Inside the concatenated payload the data sits under an "initialData" key
# as a plain JSON array of repo objects:
#   {"id":..,"date":"2026-08-03T00:00:00Z","rank":1,"score":13475,
#    "full_name":"owner/repo","language":"PowerShell",
#    "repository_stars":15341,"repository_stars_gained":2111,
#    "repository_forks":2279,"repository_description":"..."}
# That is strictly richer than the old scrape could ever produce.
#
# Re-verify with:
#   curl -s https://trendshift.io/ | grep -c '\\"full_name\\"'

_PUSH_RX = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_INITIAL_DATA_KEY = '"initialData":'


def _flight_payload(html: str) -> str:
    """Concatenate and unescape every __next_f flight chunk in the page.

    Each chunk's argument is a valid JSON string literal, so json.loads
    handles the unescaping. Chunks that fail to decode are skipped rather
    than aborting — a single malformed chunk shouldn't lose the rest.
    """
    parts: list[str] = []
    for m in _PUSH_RX.finditer(html):
        try:
            parts.append(json.loads(m.group(1)))
        except (json.JSONDecodeError, ValueError):
            continue
    return "".join(parts)


def _scan_json_array(text: str, start: int) -> str | None:
    """Return the JSON array literal beginning at `text[start]` ('['),
    tracking string state so brackets inside strings don't miscount.
    None if it never closes."""
    if start >= len(text) or text[start] != "[":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _extract_repo_rows(html: str) -> list[dict]:
    """Pull the raw repo dicts out of a trendshift page. [] if the payload
    shape changed — callers must report that honestly, never fabricate."""
    for blob in (_flight_payload(html), html):
        if not blob:
            continue
        pos = 0
        while True:
            k = blob.find(_INITIAL_DATA_KEY, pos)
            if k == -1:
                break
            pos = k + len(_INITIAL_DATA_KEY)
            arr_start = pos
            while arr_start < len(blob) and blob[arr_start] in " \t\r\n":
                arr_start += 1
            literal = _scan_json_array(blob, arr_start)
            if not literal:
                continue
            try:
                rows = json.loads(literal)
            except (json.JSONDecodeError, ValueError):
                continue
            rows = [r for r in rows
                    if isinstance(r, dict) and r.get("full_name")]
            if rows:
                return rows
    return []


def _parse_trending(html: str, *, language: str | None = None,
                    limit: int = 10, since: str = "today") -> list[dict]:
    """Shape the extracted rows for the model.

    `language` is a case-insensitive substring match against the repo's
    language; rows with no language are excluded when a filter is set, so
    the filter can't quietly pass unknowns through. `limit` caps the
    result. Rows arrive pre-sorted by rank.
    """
    out: list[dict] = []
    seen: set[str] = set()

    for r in _extract_repo_rows(html):
        full_name = str(r.get("full_name") or "").strip()
        if not full_name or full_name in seen:
            continue
        lang = str(r.get("language") or r.get("repository_language") or "").strip()
        if language and (not lang or language.lower() not in lang.lower()):
            continue
        seen.add(full_name)
        out.append({
            "full_name": full_name,
            "url": f"https://github.com/{full_name}",
            "description": str(r.get("repository_description") or "").strip(),
            "language": lang,
            "rank": r.get("rank"),
            "stars": r.get("repository_stars"),
            "stars_gained": r.get("repository_stars_gained"),
            "forks": r.get("repository_forks"),
            "date": r.get("date"),
            "momentum_window": since,
        })
        if len(out) >= limit:
            break

    return out


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def trendshift_trending_fn(args, *, ctx) -> str:
    """List currently trending GitHub repos on TrendShift.io.

    Args:
      language (str, optional) — filter e.g. "python", "rust", "go".
        Substring match on the language cell. None = no filter.
      limit    (int, default 10, max 25) — how many to return.
      since    (str, default "today", also "week" / "month") — which
        momentum window to read.

    Returns a JSON list of repos. Empty list + an inline note means
    trendshift.io returned markup we couldn't parse (the model should
    tell Owner it tried but the page structure changed).
    """
    if not ZARA_TRENDSHIFT:
        return _disabled()

    language = (args.get("language") or "").strip() or None
    raw_limit = args.get("limit")
    try:
        # 0 is a valid "give me nothing-ish" request — use `is None` not
        # `or 10` or `int("0")` falls back to the default.
        limit = 10 if raw_limit is None else int(raw_limit)
    except (TypeError, ValueError):
        limit = 10
    limit = max(1, min(25, limit))
    since = (args.get("since") or "today").strip().lower()
    if since not in _SINCE_PATHS:
        since = "today"

    path = _SINCE_PATHS[since]

    body = _get(path)
    if "_error" in body:
        return (f"[error] trendshift fetch failed: {body['_error']} "
                f"(status={body.get('_status')}). Tell Owner the site "
                "looks down — do not invent a trending list.")

    html = body.get("_html", "")
    if not html:
        # Future: if trendshift ships a JSON API we can short-circuit.
        return json.dumps({
            "_note": "TrendShift returned no body — site may be empty or HTML-only.",
            "results": [],
        }, indent=2)

    repos = _parse_trending(html, language=language,
                            limit=limit, since=since)
    if not repos:
        return json.dumps({
            "_note": ("TrendShift returned HTML but no parseable repo cards. "
                      "The site markup may have shifted. Quote this note to "
                      "Owner — no fabricated list."),
            "results": [],
            "_url": TRENDSHIFT_URL + ("/" + path if path else ""),
        }, indent=2)

    return json.dumps({
        "results": repos,
        "count": len(repos),
        "since": since,
        "language_filter": language,
        "_url": TRENDSHIFT_URL + ("/" + path if path else ""),
    }, indent=2, ensure_ascii=False)