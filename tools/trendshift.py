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


# --- HTML parsing -----------------------------------------------------------
# TrendShift's homepage is HTML, not a public JSON API. We parse the repo
# cards directly. Each card looks like:
#   <li class="repo-list-item">
#     <a href="https://github.com/OWNER/REPO">
#       <img alt="OWNER/REPO" />
#       <span class="repo-name">REPO</span>
#       <p class="repo-description">DESCRIPTION</p>
#       <span class="repo-language">LANGUAGE</span>
#       <span class="repo-stars">+123</span>
#     </a>
#   </li>
# The exact class names have shifted between site revisions — match on the
# stable structural cues (GitHub URL + adjacent text) instead.

_REPO_HREF_RX = re.compile(
    r'<a[^>]+href="(https://github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+))"',
)
_LANG_RX = re.compile(
    r'class="[^"]*language[^"]*"[^>]*>\s*([^<]+?)\s*<', re.IGNORECASE,
)
_DESC_RX = re.compile(
    r'class="[^"]*description[^"]*"[^>]*>\s*([^<]+?)\s*<', re.IGNORECASE,
)
_STAR_DELTA_RX = re.compile(
    r'([+−-]\s*\d[\d,]*)\s*stars?\s*(today|this week|this month)',
    re.IGNORECASE,
)


def _parse_trending_html(html: str, *, language: str | None = None,
                         limit: int = 10, since: str = "today") -> list[dict]:
    """Extract repo entries from a trendshift.io HTML page.

    `language` filters to repos with a matching `<language>` cell (case-
    insensitive substring). `limit` caps the result. `since` controls
    which bucket: 'today' is the default homepage; 'week' and 'month' go
    to the period-specific pages.

    Returns a list of dicts shaped for the model:
      [{full_name, url, description, language, stars_today,
        momentum_window}, ...]

    Robust to markup shifts — if a regex misses, the field is "" rather
    than the whole entry failing.
    """
    path = ""
    if since == "week":
        path = "trending"
    elif since == "month":
        path = "trending/monthly"
    # For 'today' we just hit the homepage; for 'week'/'month' TrendShift
    # has dedicated pages. If the page didn't change, the homepage scrape
    # below still works for the daily bucket.

    out: list[dict] = []
    seen_full_names: set[str] = set()

    # Walk the HTML one repo card at a time so description/language
    # associations stay local to the card, not global.
    # Naive but bounded: split on <a ...github.com/...> anchors.
    for m in _REPO_HREF_RX.finditer(html):
        full_name = f"{m.group(2)}/{m.group(3)}"
        if full_name in seen_full_names:
            continue
        seen_full_names.add(full_name)

        # Look at the next ~1.5KB after the anchor for the surrounding
        # description/language markup. Bound the chunk on the next card
        # anchor or </li> so a sparse card doesn't pick up the next
        # card's description. Bounded so a giant page can't OOM either.
        start = m.end()
        end = min(start + 1500, len(html))
        next_card = _REPO_HREF_RX.search(html, start)
        end_li = html.find("</li>", start)
        cut_candidates = [end]
        if next_card:
            cut_candidates.append(next_card.start())
        if end_li != -1:
            cut_candidates.append(end_li)
        end = min(cut_candidates)
        chunk = html[start:end]

        desc = ""
        dm = _DESC_RX.search(chunk)
        if dm:
            desc = dm.group(1).strip()

        lang = ""
        lm = _LANG_RX.search(chunk)
        if lm:
            lang = lm.group(1).strip()

        stars = ""
        sm = _STAR_DELTA_RX.search(chunk)
        if sm:
            stars = sm.group(1).strip()

        if language:
            # A language filter is meaningful only for cards that actually
            # have a language cell — an empty cell is "unknown" and should
            # be excluded so the filter is honest.
            if not lang or language.lower() not in lang.lower():
                continue

        out.append({
            "full_name": full_name,
            "url": m.group(1),
            "description": desc,
            "language": lang,
            "stars_today": stars,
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
    if since not in ("today", "week", "month"):
        since = "today"

    path = ""
    if since == "week":
        path = "trending"
    elif since == "month":
        path = "trending/monthly"

    body = _get(path)
    if "_error" in body:
        return (f"[error] trendshift fetch failed: {body['_error']} "
                f"(status={body.get('_status')}). Try tencentdb_health-style "
                "probe or just say the site is down.")

    html = body.get("_html", "")
    if not html:
        # Future: if trendshift ships a JSON API we can short-circuit.
        return json.dumps({
            "_note": "TrendShift returned no body — site may be empty or HTML-only.",
            "results": [],
        }, indent=2)

    repos = _parse_trending_html(html, language=language,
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