"""
anime_tools — anime search, discovery, recommendations and a watchlist.

Backed by AniList's public GraphQL API (https://graphql.anilist.co): no API
key, no account, ~0.75s round trip from the Pi, and richer than the
alternative. Jikan/MyAnimeList was tried first and rejected — it answered
/top/anime with 200 but returned `504 ... MyAnimeList may be down` for a plain
search in the same minute, which would have made every one of these tools
intermittently useless.

Skills exposed:
    anime_search      — look up a title, full details
    anime_popular     — trending now / all-time / top-rated / this season
    anime_recommend   — "if you liked X, watch these" (AniList's own rec graph)
    anime_discover    — browse by genre(s), year, format
    anime_random      — a random pick, optionally genre-filtered
    anime_airing      — next episode + countdown for an airing show
    anime_watchlist   — add / remove / list Owner's watchlist (local JSON)

Adult titles are excluded from the *discovery* tools (popular/discover/random)
by default and included in direct search, on the reasoning that Owner naming a
title is asking for that title, while "show me popular anime" is not.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

_API = "https://graphql.anilist.co"
# 25s per attempt: a healthy call is <1s, but the slow tail measured on this
# Pi ran to 21s, so a tighter timeout would discard responses that were about
# to arrive.
_TIMEOUT = 25
_RETRIES = 3

# AniList allows ~90 req/min. Nothing here fans out, but a tiny floor between
# calls keeps a chatty turn (search -> recommend -> airing) from tripping 429.
_MIN_GAP = 0.35
_last_call = 0.0

_MEDIA_FIELDS = """
    id
    title { romaji english }
    format
    status
    episodes
    duration
    seasonYear
    season
    averageScore
    popularity
    genres
    isAdult
    siteUrl
    description(asHtml: false)
    nextAiringEpisode { episode timeUntilAiring }
"""


def _watchlist_path() -> Path:
    base = os.environ.get("AGENT_DATA_DIR") or "/tmp"
    return Path(base) / "anime_watchlist.json"


def _gql(query: str, variables: dict) -> dict:
    """POST a GraphQL query, retrying transport failures. Raises on real errors.

    AniList is reachable from the Pi but wildly inconsistent — four identical
    calls measured 25s (timeout), 1.8s, 21.3s and 0.6s. A single attempt would
    therefore fail a noticeable share of the time for no reason other than
    luck, so transport errors and 5xx are retried. GraphQL-level errors (bad
    query, unknown field) are NOT retried: they fail identically every time.
    """
    global _last_call
    last_err: Optional[Exception] = None
    for attempt in range(_RETRIES):
        gap = time.time() - _last_call
        if gap < _MIN_GAP:
            time.sleep(_MIN_GAP - gap)
        try:
            r = requests.post(
                _API,
                json={"query": query, "variables": variables},
                headers={"Content-Type": "application/json",
                         "Accept": "application/json"},
                timeout=_TIMEOUT,
            )
            _last_call = time.time()
            if r.status_code == 429:
                # rate limited: honour Retry-After when present
                wait = float(r.headers.get("Retry-After") or 2)
                if attempt < _RETRIES - 1:
                    time.sleep(min(wait, 10))
                    continue
                raise RuntimeError("AniList rate limit — try again in a minute")
            if 500 <= r.status_code < 600:
                last_err = RuntimeError(f"AniList HTTP {r.status_code}")
                if attempt < _RETRIES - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err
            if r.status_code != 200:
                raise RuntimeError(f"AniList HTTP {r.status_code}")
            data = r.json()
            if data.get("errors"):
                msg = "; ".join(e.get("message", "?") for e in data["errors"])
                raise RuntimeError(f"AniList: {msg}")
            return data.get("data") or {}
        except (requests.Timeout, requests.ConnectionError) as e:
            _last_call = time.time()
            last_err = e
            if attempt < _RETRIES - 1:
                logger.warning("anime: AniList %s, retry %d/%d",
                               type(e).__name__, attempt + 1, _RETRIES - 1)
                time.sleep(1.0 * (attempt + 1))
                continue
    raise RuntimeError(
        f"AniList unreachable after {_RETRIES} tries ({type(last_err).__name__})")


def _vars(**kw) -> dict:
    """GraphQL variables with None values REMOVED, not passed as null.

    AniList distinguishes an absent variable from an explicit null and treats
    the null as a constraint. Measured: passing `seasonYear: null,
    format: null` alongside genre "Psychological" returned ONE title (the
    obscure "World End Economica"); omitting those keys returned 50, led by
    Death Note. Deep pages went from 0 items to a full 50. Every builder here
    must go through this instead of hand-rolling a dict with None values.
    """
    return {k: v for k, v in kw.items() if v is not None}


def _title(m: dict) -> str:
    t = m.get("title") or {}
    return t.get("english") or t.get("romaji") or "?"


def _clean(text: Optional[str], limit: int = 260) -> str:
    if not text:
        return ""
    text = (text.replace("<br>", " ").replace("<br/>", " ")
                .replace("<i>", "").replace("</i>", "")
                .replace("<b>", "").replace("</b>", ""))
    text = " ".join(text.split())
    return text[:limit].rstrip() + "…" if len(text) > limit else text


def _countdown(seconds: Optional[int]) -> str:
    if not seconds:
        return ""
    d, rem = divmod(int(seconds), 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d:
        return f"{d}d {h}h"
    return f"{h}h {m}m" if h else f"{m}m"


def _line(m: dict, *, index: Optional[int] = None) -> str:
    """One compact result line."""
    bits = []
    score = m.get("averageScore")
    if score:
        bits.append(f"{score}%")
    if m.get("seasonYear"):
        bits.append(str(m["seasonYear"]))
    if m.get("format"):
        bits.append(str(m["format"]).replace("_", " ").title())
    eps = m.get("episodes")
    if eps:
        bits.append(f"{eps} eps")
    status = (m.get("status") or "").replace("_", " ").lower()
    if status == "releasing":
        nxt = m.get("nextAiringEpisode") or {}
        cd = _countdown(nxt.get("timeUntilAiring"))
        bits.append(f"airing — ep {nxt.get('episode', '?')} in {cd}" if cd else "airing")
    head = f"{index}. " if index is not None else "• "
    out = f"{head}{_title(m)} ({', '.join(bits)})" if bits else f"{head}{_title(m)}"
    genres = ", ".join((m.get("genres") or [])[:4])
    if genres:
        out += f"\n   {genres}"
    desc = _clean(m.get("description"), 200)
    if desc:
        out += f"\n   {desc}"
    return out


def _render(items: list, header: str, *, numbered: bool = True) -> str:
    if not items:
        return f"❌ nothing found for: {header}"
    lines = [header, ""]
    for i, m in enumerate(items, 1):
        lines.append(_line(m, index=i if numbered else None))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
_SEARCH_Q = """
query ($q: String, $n: Int) {
  Page(perPage: $n) {
    media(search: $q, type: ANIME, sort: SEARCH_MATCH) { %s }
  }
}
""" % _MEDIA_FIELDS


def _search(query: str, limit: int = 5) -> list:
    data = _gql(_SEARCH_Q, {"q": query, "n": max(1, min(limit, 15))})
    return ((data.get("Page") or {}).get("media") or [])


async def anime_search_fn(args, *, ctx=None):
    q = (args.get("query") or "").strip()
    if not q:
        return "❌ query is required (the anime's name)"
    limit = int(args.get("limit") or 5)
    try:
        items = await asyncio.to_thread(_search, q, limit)
    except Exception as e:
        return f"❌ anime search failed: {e}"
    if not items:
        return f"❌ no anime found matching {q!r}"
    return _render(items, f"🔎 Results for “{q}”:")


# ---------------------------------------------------------------------------
# popular / trending / seasonal
# ---------------------------------------------------------------------------
_POPULAR_Q = """
query ($sort: [MediaSort], $n: Int, $season: MediaSeason, $year: Int,
       $status: MediaStatus) {
  Page(perPage: $n) {
    media(type: ANIME, sort: $sort, isAdult: false, season: $season,
          seasonYear: $year, status: $status) { %s }
  }
}
""" % _MEDIA_FIELDS

_SEASONS = ["WINTER", "SPRING", "SUMMER", "FALL"]


def _current_season() -> tuple[str, int]:
    import datetime as _dt
    now = _dt.datetime.now()
    return _SEASONS[(now.month - 1) // 3], now.year


def _popular(kind: str, limit: int) -> tuple[list, str]:
    n = max(1, min(limit, 20))
    kind = (kind or "trending").strip().lower()
    if kind in ("trending", "now", "hot"):
        data = _gql(_POPULAR_Q, {"sort": ["TRENDING_DESC"], "n": n})
        header = "🔥 Trending right now:"
    elif kind in ("top", "top_rated", "best", "rated"):
        data = _gql(_POPULAR_Q, {"sort": ["SCORE_DESC"], "n": n})
        header = "🏆 Highest rated of all time:"
    elif kind in ("popular", "all_time", "alltime"):
        data = _gql(_POPULAR_Q, {"sort": ["POPULARITY_DESC"], "n": n})
        header = "⭐ Most popular of all time:"
    elif kind in ("season", "seasonal", "this_season", "airing"):
        season, year = _current_season()
        data = _gql(_POPULAR_Q, {"sort": ["POPULARITY_DESC"], "n": n,
                                 "season": season, "year": year})
        header = f"📺 Popular this season ({season.title()} {year}):"
    elif kind in ("upcoming", "next", "soon"):
        data = _gql(_POPULAR_Q, {"sort": ["POPULARITY_DESC"], "n": n,
                                 "status": "NOT_YET_RELEASED"})
        header = "🗓️ Most anticipated upcoming:"
    else:
        data = _gql(_POPULAR_Q, {"sort": ["TRENDING_DESC"], "n": n})
        header = "🔥 Trending right now:"
    return ((data.get("Page") or {}).get("media") or []), header


async def anime_popular_fn(args, *, ctx=None):
    kind = args.get("kind") or "trending"
    limit = int(args.get("limit") or 10)
    try:
        items, header = await asyncio.to_thread(_popular, kind, limit)
    except Exception as e:
        return f"❌ couldn't fetch popular anime: {e}"
    return _render(items, header)


# ---------------------------------------------------------------------------
# recommendations
# ---------------------------------------------------------------------------
_RECS_Q = """
query ($id: Int, $n: Int) {
  Media(id: $id, type: ANIME) {
    title { romaji english }
    recommendations(sort: RATING_DESC, perPage: $n) {
      nodes { mediaRecommendation { %s } }
    }
  }
}
""" % _MEDIA_FIELDS


def _recommend(title: str, limit: int) -> tuple[list, str]:
    found = _search(title, 1)
    if not found:
        return [], f"❌ couldn't find an anime called {title!r}"
    seed = found[0]
    data = _gql(_RECS_Q, {"id": seed["id"], "n": max(1, min(limit, 20))})
    nodes = (((data.get("Media") or {}).get("recommendations") or {})
             .get("nodes") or [])
    recs = [n["mediaRecommendation"] for n in nodes
            if n.get("mediaRecommendation")]
    return recs, f"🎬 Because you liked **{_title(seed)}**:"


async def anime_recommend_fn(args, *, ctx=None):
    title = (args.get("title") or "").strip()
    if not title:
        return "❌ title is required — the anime to base recommendations on"
    limit = int(args.get("limit") or 8)
    try:
        items, header = await asyncio.to_thread(_recommend, title, limit)
    except Exception as e:
        return f"❌ recommendation lookup failed: {e}"
    if not items:
        return header if header.startswith("❌") else \
            f"❌ AniList has no recommendations listed for {title!r}"
    return _render(items, header)


# ---------------------------------------------------------------------------
# discover by genre
# ---------------------------------------------------------------------------
_DISCOVER_Q = """
query ($genres: [String], $n: Int, $year: Int, $format: MediaFormat,
       $sort: [MediaSort]) {
  Page(perPage: $n) {
    media(type: ANIME, genre_in: $genres, seasonYear: $year, format: $format,
          sort: $sort, isAdult: false) { %s }
  }
}
""" % _MEDIA_FIELDS

VALID_GENRES = [
    "Action", "Adventure", "Comedy", "Drama", "Ecchi", "Fantasy", "Horror",
    "Mahou Shoujo", "Mecha", "Music", "Mystery", "Psychological", "Romance",
    "Sci-Fi", "Slice of Life", "Sports", "Supernatural", "Thriller",
]


def _norm_genre(g: str) -> Optional[str]:
    g = (g or "").strip().lower()
    for v in VALID_GENRES:
        if v.lower() == g:
            return v
    aliases = {"scifi": "Sci-Fi", "sci fi": "Sci-Fi", "slice of life": "Slice of Life",
               "romcom": "Romance", "isekai": "Fantasy", "shounen": "Action",
               "magical girl": "Mahou Shoujo", "psych": "Psychological"}
    return aliases.get(g)


def _discover(genres: list, year, fmt, sort_by: str, limit: int) -> tuple[list, str]:
    norm = [x for x in (_norm_genre(g) for g in genres) if x]
    if genres and not norm:
        raise RuntimeError(
            "unknown genre — valid ones are: " + ", ".join(VALID_GENRES))
    sort_map = {"score": "SCORE_DESC", "popularity": "POPULARITY_DESC",
                "trending": "TRENDING_DESC", "newest": "START_DATE_DESC"}
    variables = _vars(
        genres=norm or None,
        n=max(1, min(limit, 20)),
        year=int(year) if year else None,
        format=((fmt or "").upper().replace(" ", "_") or None),
        sort=[sort_map.get((sort_by or "score").lower(), "SCORE_DESC")],
    )
    data = _gql(_DISCOVER_Q, variables)
    label = " + ".join(norm) if norm else "anime"
    if year:
        label += f" from {year}"
    return ((data.get("Page") or {}).get("media") or []), f"🎯 Best {label}:"


async def anime_discover_fn(args, *, ctx=None):
    genres = args.get("genres") or []
    if isinstance(genres, str):
        genres = [g.strip() for g in genres.replace("/", ",").split(",") if g.strip()]
    try:
        items, header = await asyncio.to_thread(
            _discover, genres, args.get("year"), args.get("format"),
            args.get("sort") or "score", int(args.get("limit") or 10))
    except Exception as e:
        return f"❌ discover failed: {e}"
    return _render(items, header)


# ---------------------------------------------------------------------------
# random
# ---------------------------------------------------------------------------
async def anime_random_fn(args, *, ctx=None):
    genres = args.get("genre") or args.get("genres") or []
    if isinstance(genres, str):
        genres = [genres]

    def _pick():
        # AniList applies `isAdult: false` AFTER pagination, so a deep page can
        # come back sparse or empty — measured page 5 -> 1 item, page 7 -> 0,
        # page 4 -> 20. Adding a genre filter makes it sparser still. So: keep
        # the page range shallow, ask for a big slice, and re-roll on an empty
        # page instead of reporting "nothing found" for a library of thousands.
        norm = [x for x in (_norm_genre(g) for g in genres) if x]
        for _ in range(3):
            page = random.randint(1, 10)
            q = _DISCOVER_Q.replace(
                "Page(perPage: $n)", f"Page(page: {page}, perPage: $n)")
            data = _gql(q, _vars(genres=norm or None, n=50,
                                 sort=["POPULARITY_DESC"]))
            pool = ((data.get("Page") or {}).get("media") or [])
            if pool:
                return random.choice(pool)
        return None

    try:
        m = await asyncio.to_thread(_pick)
    except Exception as e:
        return f"❌ random pick failed: {e}"
    if not m:
        return "❌ couldn't find anything to suggest"
    return "🎲 Random pick:\n\n" + _line(m)


# ---------------------------------------------------------------------------
# airing
# ---------------------------------------------------------------------------
async def anime_airing_fn(args, *, ctx=None):
    title = (args.get("title") or "").strip()
    if not title:
        return "❌ title is required"
    try:
        found = await asyncio.to_thread(_search, title, 1)
    except Exception as e:
        return f"❌ lookup failed: {e}"
    if not found:
        return f"❌ no anime found matching {title!r}"
    m = found[0]
    name = _title(m)
    status = (m.get("status") or "").replace("_", " ").lower()
    nxt = m.get("nextAiringEpisode") or {}
    if nxt.get("timeUntilAiring"):
        return (f"📺 {name}\nEpisode {nxt.get('episode', '?')} airs in "
                f"{_countdown(nxt['timeUntilAiring'])}.")
    if status == "finished":
        return (f"📺 {name} has finished airing"
                + (f" — {m['episodes']} episodes total." if m.get("episodes") else "."))
    if status == "not yet released":
        return f"📺 {name} hasn't started airing yet."
    return f"📺 {name}: {status or 'status unknown'}, no upcoming episode scheduled."


# ---------------------------------------------------------------------------
# watchlist
# ---------------------------------------------------------------------------
def _load_watchlist() -> list:
    p = _watchlist_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8")) or []
    except Exception:
        return []


def _save_watchlist(items: list) -> None:
    p = _watchlist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


async def anime_watchlist_fn(args, *, ctx=None):
    action = (args.get("action") or "list").strip().lower()
    title = (args.get("title") or "").strip()
    items = _load_watchlist()

    if action == "list":
        if not items:
            return "📋 Watchlist is empty."
        lines = ["📋 Watchlist:", ""]
        for i, it in enumerate(items, 1):
            lines.append(f"{i}. {it.get('title')}"
                         + (f" — {it['note']}" if it.get("note") else ""))
        return "\n".join(lines)

    if action == "add":
        if not title:
            return "❌ title is required to add"
        try:
            found = await asyncio.to_thread(_search, title, 1)
        except Exception:
            found = []
        canonical = _title(found[0]) if found else title
        if any((it.get("title") or "").lower() == canonical.lower() for it in items):
            return f"✅ {canonical} is already on the watchlist."
        entry = {"title": canonical, "added": time.strftime("%Y-%m-%d")}
        if found:
            entry["url"] = found[0].get("siteUrl")
            if args.get("note"):
                entry["note"] = args["note"]
        items.append(entry)
        _save_watchlist(items)
        return f"✅ Added **{canonical}** to the watchlist ({len(items)} total)."

    if action in ("remove", "delete"):
        if not title:
            return "❌ title is required to remove"
        keep = [it for it in items
                if (it.get("title") or "").lower() != title.lower()]
        if len(keep) == len(items):
            return f"❌ {title!r} is not on the watchlist."
        _save_watchlist(keep)
        return f"✅ Removed {title} ({len(keep)} left)."

    return "❌ action must be one of: list, add, remove"
