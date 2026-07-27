"""
jobs — key-less job search across several free, no-signup job boards.

Replaces the dead JSearch/RapidAPI path (its `/search` endpoint 404s on
the provider side, 2026-06).  These backends need NO API key and return
real listings today:

  - Remotive   (remotive.com/api)          — remote tech jobs, ?search=
  - RemoteOK   (remoteok.com/api)          — remote tech jobs, ?tags=
  - Arbeitnow  (arbeitnow.com/api)         — EU/remote board, full list
  - Jobicy     (jobicy.com/api/v2)         — remote jobs, ?tag=&geo=

Each is normalised to a common dict shape so the caller (the `job_search`
gateway skill) can rank them with the local Ollama model.  Everything is
best-effort: a backend that errors or rate-limits is skipped, never fatal.

Note: these are remote-leaning boards.  A location like "Mumbai" is used
as a *soft* filter (matched against the listing's location/tags) and to
prefer remote+India results; it does not guarantee on-site local listings
the way a paid aggregator would.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_UA = "Mozilla/5.0 (compatible; ZaraJobSearch/1.0)"
_TIMEOUT = 20


def _get_json(url: str):
    """GET a URL and parse JSON.  Returns None on any failure (caller skips)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        logger.warning("job source failed %s: %s", url.split("?")[0], e)
        return None


def _clean(text: str, limit: int = 400) -> str:
    """Strip HTML tags + collapse whitespace from a description blob."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


# --------------------------------------------------------------------------
# per-source fetchers — each returns a list of normalised job dicts
# --------------------------------------------------------------------------

def _from_remotive(query: str, limit: int) -> list[dict]:
    q = urllib.parse.quote(query or "")
    data = _get_json(f"https://remotive.com/api/remote-jobs?search={q}&limit={limit}")
    out = []
    for j in (data or {}).get("jobs", []):
        out.append({
            "title": j.get("title", ""),
            "company": j.get("company_name", ""),
            "location": j.get("candidate_required_location", "") or "Remote",
            "url": j.get("url", ""),
            "type": j.get("job_type", ""),
            "tags": j.get("tags", []) or [],
            "description": _clean(j.get("description", "")),
            "posted": j.get("publication_date", ""),
            "source": "Remotive",
        })
    return out


def _from_remoteok(query: str, limit: int) -> list[dict]:
    # RemoteOK takes a single tag; use the first meaningful query word.
    tag = ""
    for w in re.findall(r"[A-Za-z+#]+", query or ""):
        if w.lower() not in {"jobs", "job", "developer", "engineer", "in", "remote"}:
            tag = w.lower()
            break
    url = "https://remoteok.com/api"
    if tag:
        url += f"?tags={urllib.parse.quote(tag)}"
    data = _get_json(url)
    out = []
    # element 0 is a legal/metadata notice, skip it
    for j in (data or [])[1:]:
        if not isinstance(j, dict):
            continue
        out.append({
            "title": j.get("position") or j.get("title", ""),
            "company": j.get("company", ""),
            "location": j.get("location", "") or "Remote",
            "url": j.get("url") or j.get("apply_url", ""),
            "type": "",
            "tags": j.get("tags", []) or [],
            "description": _clean(j.get("description", "")),
            "posted": j.get("date", ""),
            "source": "RemoteOK",
        })
        if len(out) >= limit:
            break
    return out


def _from_arbeitnow(query: str, limit: int) -> list[dict]:
    data = _get_json("https://www.arbeitnow.com/api/job-board-api")
    out = []
    for j in (data or {}).get("data", []):
        out.append({
            "title": j.get("title", ""),
            "company": j.get("company_name", ""),
            "location": j.get("location", "") or ("Remote" if j.get("remote") else ""),
            "url": j.get("url", ""),
            "type": ", ".join(j.get("job_types", []) or []),
            "tags": j.get("tags", []) or [],
            "description": _clean(j.get("description", "")),
            "posted": str(j.get("created_at", "")),
            "source": "Arbeitnow",
        })
    return out


def _from_jobicy(query: str, limit: int) -> list[dict]:
    tag = ""
    for w in re.findall(r"[A-Za-z+#]+", query or ""):
        if w.lower() not in {"jobs", "job", "in", "remote"}:
            tag = w.lower()
            break
    url = f"https://jobicy.com/api/v2/remote-jobs?count={max(limit, 20)}"
    if tag:
        url += f"&tag={urllib.parse.quote(tag)}"
    data = _get_json(url)
    out = []
    for j in (data or {}).get("jobs", []):
        out.append({
            "title": j.get("jobTitle", ""),
            "company": j.get("companyName", ""),
            "location": j.get("jobGeo", "") or "Remote",
            "url": j.get("url", ""),
            "type": ", ".join(j.get("jobType", []) or []) if isinstance(j.get("jobType"), list) else (j.get("jobType") or ""),
            "tags": [j.get("jobIndustry", "")] if j.get("jobIndustry") else [],
            "description": _clean(j.get("jobExcerpt", "")),
            "posted": j.get("pubDate", ""),
            "source": "Jobicy",
        })
    return out


_SOURCES = [_from_remotive, _from_remoteok, _from_jobicy, _from_arbeitnow]


# --------------------------------------------------------------------------
# filtering + dedup
# --------------------------------------------------------------------------

def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#]+", (s or "").lower()) if len(w) > 1}


def _tags_str(job: dict) -> str:
    """Flatten a job's tags (which may be strings, nested lists, or junk)
    into one space-joined string for matching/display."""
    tags = job.get("tags") or []
    parts = []
    for t in tags:
        if isinstance(t, str):
            parts.append(t)
        elif isinstance(t, (list, tuple)):
            parts.extend(str(x) for x in t)
        elif t:
            parts.append(str(t))
    return " ".join(parts)


_STOP = {"jobs", "job", "in", "for", "the", "a", "an", "remote", "find", "me",
         "developer", "engineer", "role", "position", "work"}


def _matches(job: dict, query: str, location: str) -> bool:
    """Soft relevance: a non-stopword query token must appear in the STRONG
    fields (title or tags) — matching only deep in the description is too
    noisy (a 'python' mention in a Meeting-Coordinator post).  Location, if
    given, loosely matches location/tags/description or the job is remote."""
    qtoks = _tokens(query) - _STOP
    strong = _tokens(job.get("title", "") + " " + _tags_str(job))
    if qtoks and not (qtoks & strong):
        return False
    if location:
        loc_hay = " ".join([
            job.get("location", ""), job.get("title", ""),
            _tags_str(job), job.get("description", ""),
        ]).lower()
        ltoks = _tokens(location) - _STOP
        if ltoks and not (ltoks & _tokens(loc_hay)) and "remote" not in loc_hay:
            return False
    return True


def _score(job: dict, query: str, location: str) -> float:
    """Relevance score used to ORDER results before the LLM ranker.  Title
    hits dominate (aggregators tag-spam every tech keyword, so a tag match is
    weak signal); a location/remote match and a fuller description add a bit."""
    qtoks = _tokens(query) - _STOP
    if not qtoks:
        return 1.0
    title_tok = _tokens(job.get("title", ""))
    tag_tok = _tokens(_tags_str(job))
    desc_tok = _tokens(job.get("description", ""))
    score = 0.0
    score += 5.0 * len(qtoks & title_tok)      # query word in the title — strong
    score += 1.0 * len(qtoks & tag_tok)        # in tags — weak (spam-prone)
    score += 0.5 * len(qtoks & desc_tok)       # in description — weakest
    if location:
        loc_hay = (job.get("location", "") + " " + _tags_str(job)).lower()
        if (_tokens(location) - _STOP) & _tokens(loc_hay):
            score += 2.0
        elif "remote" in (job.get("location", "") or "").lower():
            score += 1.0                        # remote is location-flexible
    return score


def search_jobs(query: str, location: str = "", limit: int = 10) -> list[dict]:
    """Fetch from all key-less sources, filter by query/location, dedup, cap.

    Returns a list of normalised job dicts:
      {title, company, location, url, type, tags, description, posted, source}
    """
    collected: list[dict] = []
    for fetch in _SOURCES:
        try:
            collected.extend(fetch(query, max(limit, 15)))
        except Exception as e:
            logger.warning("job source %s raised: %s", getattr(fetch, "__name__", "?"), e)

    seen: set = set()
    results: list[dict] = []
    for j in collected:
        if not j.get("title") or not j.get("url"):
            continue
        key = (j["title"].strip().lower(), (j.get("company", "") or "").strip().lower())
        if key in seen:
            continue
        if not _matches(j, query, location):
            continue
        seen.add(key)
        j["_score"] = _score(j, query, location)
        results.append(j)

    # If the location filter was too strict and nuked everything, fall back
    # to query-only matches so the user still gets results.
    if not results and location:
        seen.clear()
        for j in collected:
            if not j.get("title") or not j.get("url"):
                continue
            key = (j["title"].strip().lower(), (j.get("company", "") or "").strip().lower())
            if key in seen or not _matches(j, query, ""):
                continue
            seen.add(key)
            j["_score"] = _score(j, query, "")
            results.append(j)

    results.sort(key=lambda j: j.get("_score", 0), reverse=True)
    return results[: max(limit, 1) * 3]  # over-return; ranker trims to `limit`
