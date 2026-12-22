"""
manga_tools — manga search, chapters, discovery and a reading list.

Backed by MangaDex's public API (https://api.mangadex.org): no key, no
account, and measured at 0.31-0.41s per call from this Pi across every
endpoint used here — noticeably steadier than AniList, whose slow tail ran
to 21s (see anime_tools). Chapters link to MangaDex's own reader, which is
where the licensed/scanlated copy actually lives; nothing here scrapes or
mirrors pages.

Written 2026-07-30 because Owner asked Zara for a specific manga and got
"I found a few sites ... you can just search for it on MangaDex" — she had
no manga tool at all, so the sites were invented. The title he wanted is a
single API call away.

Skills exposed:
    manga_search    — look up a title, full details
    manga_chapters  — list a manga's chapters with direct read links
    manga_popular   — most-followed / top-rated / recently updated
    manga_discover  — browse by tag(s), demographic, status, year
    manga_random    — a random pick, optionally tag-filtered
    manga_readlist  — add / remove / list Owner's reading list (local JSON)

Adult ratings are excluded from the *discovery* tools and allowed in direct
search, on the same reasoning anime_tools uses: naming a title is asking for
that title, "show me popular manga" is not.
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

_API = "https://api.mangadex.org"
# A healthy call is <0.5s. 25s matches anime_tools: generous enough that a
# slow response is waited out rather than discarded, short enough that a
# dead endpoint doesn't hold a Telegram turn open.
_TIMEOUT = 25
_RETRIES = 3

# MangaDex documents ~5 req/s per IP. Nothing here fans out, but a floor
# keeps a chatty turn (search -> chapters -> readlist) well under it.
_MIN_GAP = 0.25
_last_call = 0.0

# MangaDex asks for an identifying User-Agent and rate-limits unnamed clients
# harder. Send one.
_HEADERS = {"User-Agent": "zara-agent/1.0 (personal assistant)",
            "Accept": "application/json"}

_SAFE_RATINGS = ["safe", "suggestive"]
_ALL_RATINGS = ["safe", "suggestive", "erotica", "pornographic"]

# Manga-side / manhwa-side / webtoon-side type filter. Maps the user-facing
# `type` arg on manga_*_fn to real MangaDex query parameters so a single
# downloader handles Korean / Chinese / webtoon comics without a parallel
# skill tree.
#
# ORIGIN IS NOT A TAG. MangaDex publishes exactly 77 tags and none of them
# are "manhwa", "webtoon" or "manhua" — origin lives on the `originalLanguage`
# attribute instead. The previous version of this table mapped those three
# types to tag *names* that do not exist, so `_tag_map()` returned nothing,
# `includedTags[]` was never sent, and the search ran completely unfiltered
# while the response header still said "(manhwa)". Verify before editing:
#   curl -s https://api.mangadex.org/manga/tag | grep -i manhwa   # -> nothing
# The only two format tags that do exist here are "Long Strip" and "Web Comic".
_TYPE_FILTERS: dict[str, dict] = {
    # type       original languages          format tag names (must exist)
    "manga":   {"langs": ["ja"],             "tags": []},
    "manhwa":  {"langs": ["ko"],             "tags": []},
    "webtoon": {"langs": ["ko"],             "tags": ["long strip"]},
    "manhua":  {"langs": ["zh", "zh-hk"],    "tags": []},
    "long":    {"langs": [],                 "tags": ["long strip"]},
    "any":     {"langs": [],                 "tags": []},
}
_VALID_TYPES = tuple(_TYPE_FILTERS.keys())

_HOST = "api.mangadex.org"
# The Pi's resolver (Tailscale MagicDNS) does not answer for this host --
# measured 0/12 successes while graphql.anilist.co went 6/6 in the same
# minute. Public resolvers answer it every time, so every call warms a
# pinned A record first. See utils/dns_fallback for the full measurement.
_dns_ready = False

_READER = "https://mangadex.org/title/"

# --- second source -------------------------------------------------------
# MangaDex is the only aggregator with a documented public API that serves
# page images (the at-home endpoint), which is why it is the one we download
# from. Its *catalogue* is the weak point: it had nothing readable for
# "Existence", so she could only say "nothing to send".
#
# MangaUpdates has an open, unauthenticated API with a far broader catalogue
# (45 hits for that same title) — metadata only, no pages. So it is the
# fallback for "what is this and where does it officially live", not a second
# download source. Comick was the obvious candidate for that and sits behind a
# Cloudflare bot challenge; getting past it means defeating an access control.
_MU_API = "https://api.mangaupdates.com/v1"
_MU_SERIES = "https://www.mangaupdates.com/series/"


def _mu_search(title: str, limit: int = 5) -> list[dict]:
    """Search MangaUpdates. Returns [] on any failure — this is a fallback and
    must never be the reason a manga command dies."""
    try:
        from utils.dns_fallback import ensure_resolvable
        ensure_resolvable("api.mangaupdates.com")
    except Exception:
        pass
    try:
        r = requests.post(f"{_MU_API}/series/search", timeout=25,
                          headers={"Content-Type": "application/json",
                                   "User-Agent": _HEADERS["User-Agent"]},
                          json={"search": title, "perpage": max(1, min(limit, 10))})
        r.raise_for_status()
        return [x.get("record", {}) for x in (r.json().get("results") or [])]
    except Exception as e:  # noqa: BLE001
        logger.debug("mangaupdates search failed: %s", e)
        return []


def _mu_english(title: str) -> Optional[dict]:
    """Is there an OFFICIAL English release, and who publishes it?

    MangaDex only knows what fan translators uploaded there. It had zero
    chapters for the manhwa Owner asked about, so Zara said she could not
    send it — true, but useless, because an official English edition existed
    the whole time and she had no way to see it.

    MangaUpdates records carry `licensed` plus a publisher list tagged by
    type, so an English licence is a direct lookup:

        licensed:  True
        publishers: Ize Press (English), LINE Webtoon (English), Naver (Original)

    Returns {title, url, publishers[], licensed} or None. Metadata and a
    link to where it is legitimately sold or serialised — this points at the
    publisher, it does not fetch pages from anywhere.
    """
    try:
        hits = _mu_search(title, 3)
    except Exception:
        return None
    for rec in hits:
        sid = rec.get("series_id")
        if not sid:
            continue
        try:
            r = requests.get(f"{_MU_API}/series/{sid}", timeout=25,
                             headers={"User-Agent": _HEADERS["User-Agent"]})
            r.raise_for_status()
            full = r.json()
        except Exception as e:  # noqa: BLE001
            logger.debug("mangaupdates series lookup failed: %s", e)
            continue
        eng = [p.get("publisher_name") for p in (full.get("publishers") or [])
               if str(p.get("type", "")).lower() == "english" and p.get("publisher_name")]
        if eng:
            return {"title": full.get("title") or rec.get("title"),
                    "url": rec.get("url") or full.get("url"),
                    "publishers": eng,
                    "licensed": bool(full.get("licensed"))}
    return None


def _official_english_note(title: str) -> str:
    """A line telling Owner where the official English edition lives, or ''."""
    info = _mu_english(title)
    if not info:
        return ""
    who = ", ".join(dict.fromkeys(info["publishers"]))[:120]
    line = f"\n\n✅ Official **English** release exists — published by {who}."
    if info.get("url"):
        line += f"\n{info['url']}"
    line += ("\nMangaDex only carries what scanlators upload there, so "
             "'not on MangaDex' does not mean 'not in English'.")
    return line


def _mu_line(rec: dict) -> str:
    bits = [f"**{rec.get('title') or 'untitled'}**"]
    meta = []
    if rec.get("year"):
        meta.append(str(rec["year"]))
    if rec.get("type"):
        meta.append(str(rec["type"]))
    rating = rec.get("bayesian_rating")
    if rating:
        meta.append(f"★{rating}")
    gen = [g.get("genre") for g in (rec.get("genres") or [])][:3]
    if gen:
        meta.append(", ".join(g for g in gen if g))
    if meta:
        bits.append("  " + " · ".join(meta))
    if rec.get("url"):
        bits.append(f"  {rec['url']}")
    return "\n".join(bits)


_CHAPTER_READER = "https://mangadex.org/chapter/"


def _readlist_path() -> Path:
    base = os.environ.get("AGENT_DATA_DIR") or "/tmp"
    return Path(base) / "manga_readlist.json"


def _get(path: str, params: dict) -> dict:
    """GET a MangaDex endpoint, retrying transport failures and 5xx.

    4xx is NOT retried — a bad UUID or an unknown tag fails identically every
    time, and retrying only delays the error message the model needs to see.
    """
    global _last_call, _dns_ready
    if not _dns_ready:
        try:
            from utils.dns_fallback import ensure_resolvable
            _dns_ready = ensure_resolvable(_HOST)
            if not _dns_ready:
                logger.warning("mangadex: %s is not resolvable by any resolver", _HOST)
        except Exception as e:
            # Never let the workaround be the thing that breaks the tool --
            # if the system resolver is fine, the request works regardless.
            logger.warning("mangadex: dns fallback unavailable (%s)", e)
            _dns_ready = True
    last_err: Optional[Exception] = None
    for attempt in range(_RETRIES):
        gap = time.time() - _last_call
        if gap < _MIN_GAP:
            time.sleep(_MIN_GAP - gap)
        try:
            r = requests.get(_API + path, params=params,
                             headers=_HEADERS, timeout=_TIMEOUT)
            _last_call = time.time()
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                # Rate limited: honour Retry-After when present.
                wait = float(r.headers.get("Retry-After") or 2)
                logger.warning("mangadex 429, waiting %ss", wait)
                time.sleep(min(wait, 10))
                last_err = RuntimeError("rate limited")
                continue
            if 500 <= r.status_code < 600:
                last_err = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            _last_call = time.time()
            last_err = e
            # A name-resolution failure mid-run means the pin expired or the
            # resolver flipped; re-pin once rather than burning the retries.
            if "NameResolution" in repr(e) or "Name or service" in repr(e):
                try:
                    from utils.dns_fallback import ensure_resolvable
                    ensure_resolvable(_HOST, force=True)
                except Exception:
                    pass
            if attempt < _RETRIES - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
    raise RuntimeError(f"mangadex unreachable after {_RETRIES} tries: {last_err}")


# ---------------------------------------------------------------------------
# field plucking — MangaDex nests everything in localised dicts
# ---------------------------------------------------------------------------
def _pick_lang(d: Any, prefer=("en", "ja-ro", "ja")) -> str:
    """Pull a string out of MangaDex's {lang: text} maps, preferring English."""
    if isinstance(d, str):
        return d
    if not isinstance(d, dict) or not d:
        return ""
    for k in prefer:
        if d.get(k):
            return str(d[k])
    return str(next(iter(d.values())))


def _title_of(m: dict) -> str:
    a = m.get("attributes", {}) or {}
    t = _pick_lang(a.get("title"))
    if t:
        return t
    for alt in a.get("altTitles") or []:
        t = _pick_lang(alt)
        if t:
            return t
    return "(untitled)"


def _tags_of(m: dict, limit: int = 6) -> list[str]:
    out = []
    for t in (m.get("attributes", {}) or {}).get("tags") or []:
        name = _pick_lang((t.get("attributes", {}) or {}).get("name"))
        if name:
            out.append(name)
    return out[:limit]


def _clean(text: str, limit: int = 300) -> str:
    """Flatten a MangaDex description to one readable paragraph."""
    if not text:
        return ""
    # Descriptions carry markdown links and bracketed source credits.
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def _render_one(m: dict, stats: Optional[dict] = None) -> str:
    a = m.get("attributes", {}) or {}
    bits = [f"**{_title_of(m)}**"]
    meta = []
    if a.get("year"):
        meta.append(str(a["year"]))
    if a.get("status"):
        meta.append(str(a["status"]).capitalize())
    if a.get("publicationDemographic"):
        meta.append(str(a["publicationDemographic"]).capitalize())
    if a.get("contentRating") and a["contentRating"] != "safe":
        meta.append(str(a["contentRating"]))
    if stats:
        rating = (stats.get("rating") or {}).get("average")
        follows = stats.get("follows")
        if rating:
            meta.append(f"★{round(float(rating), 1)}")
        if follows:
            meta.append(f"{int(follows):,} readers")
    if meta:
        bits.append("  " + " · ".join(meta))
    tags = _tags_of(m)
    if tags:
        bits.append("  " + ", ".join(tags))
    desc = _clean(_pick_lang(a.get("description")))
    if desc:
        bits.append("  " + desc)
    bits.append("  " + _READER + m.get("id", ""))
    return "\n".join(bits)


def _render(items: list[dict], header: str, stats: Optional[dict] = None) -> str:
    stats = stats or {}
    body = "\n\n".join(_render_one(m, stats.get(m.get("id"))) for m in items)
    return f"{header}\n\n{body}"


def _stats_for(ids: list[str]) -> dict:
    """Ratings/follow counts for up to 100 manga in one call. {} on failure --
    stats are decoration, they must never fail a lookup."""
    if not ids:
        return {}
    try:
        d = _get("/statistics/manga", {"manga[]": ids[:100]})
        return d.get("statistics", {}) or {}
    except Exception as e:
        logger.warning("mangadex stats failed: %s", e)
        return {}


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def _search(query: str, limit: int, ratings: Optional[list[str]] = None,
            type_filter: Optional[str] = None) -> list[dict]:
    """`type_filter` is one of 'manga'|'manhwa'|'webtoon'|'long'|'manhua'|'any'
    (or None = no filter). Adds `includedTags[]` to the MangaDex call so a
    search for 'tower of god' with type=webtoon returns Korean webtoons
    first instead of a mishmash."""
    params: dict = {
        "title": query,
        "limit": max(1, min(limit, 20)),
        "contentRating[]": ratings if ratings is not None else _ALL_RATINGS,
        "order[relevance]": "desc",
    }
    if type_filter and type_filter.lower() != "any":
        # Propagates TypeFilterUnavailable — the caller turns it into a
        # visible "❌ can't filter by X" rather than an unfiltered list
        # mislabelled with the type the user asked for.
        params.update(_type_params(type_filter))
    d = _get("/manga", params)
    return d.get("data", []) or []


async def manga_search_fn(args, *, ctx=None):
    q = (args.get("query") or "").strip()
    if not q:
        return "❌ query is required (the manga's name)"
    limit = int(args.get("limit") or 5)
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"
    try:
        items = await asyncio.to_thread(_search, q, limit,
                                        type_filter=type_filter)
    except Exception as e:
        return f"❌ manga search failed: {e}"
    if not items:
        hint = ""
        if type_filter in ("manhwa", "webtoon"):
            hint = " (try type='any' if you want Japanese manga too)"
        return f"❌ no {type_filter} found matching {q!r}{hint}"
    stats = await asyncio.to_thread(_stats_for, [m["id"] for m in items])
    header = f"📚 Results for “{q}” ({type_filter}):" if type_filter != "any" \
             else f"📚 Results for “{q}”:"
    return _render(items, header, stats)


# ---------------------------------------------------------------------------
# chapters — "get me the manga" ends here
# ---------------------------------------------------------------------------
def _resolve(title: str, type_filter: Optional[str] = None,
             lang: Optional[str] = None) -> Optional[dict]:
    """Best-match manga for a free-text title, or None. `type_filter`
    narrows to manhwa/webtoon/etc; pass None for 'any'.

    Ranks the top few hits instead of blindly taking the first. MangaDex
    carries spin-offs, doujin and abandoned duplicates under near-identical
    titles, and text relevance alone happily puts an empty stub above the
    real series. Measured 2026-08-05 on "Omniscient Reader":

        [0] Omniscient Reader's Viewpoint (Book Ver)   0 languages   <- was picked
        [5] Jeonjijeok Dokja Sijeom                   19 languages, en

    Owner hit exactly that: a title he could read in English reported as
    Korean/Portuguese only, because the entry answering was not the series.

    An entry that actually HAS the language asked for wins; then the one with
    the most translations; search relevance only breaks ties. Reading is the
    point, so a title nobody has translated is the worst possible match.
    """
    items = _search(title, 6, type_filter=type_filter)
    if not items:
        return None

    def langs_of(m: dict) -> list:
        return ((m or {}).get("attributes") or {}).get("availableTranslatedLanguages") or []

    def rank(pair):
        idx, m = pair
        ls = langs_of(m)
        has_lang = 1 if (lang and lang in ls) else 0
        return (-has_lang, -len(ls), idx)      # idx keeps relevance for ties

    return sorted(list(enumerate(items)), key=rank)[0][1]


def _chapters(manga_id: str, lang: str, limit: int, newest: bool) -> tuple[list[dict], int]:
    d = _get(f"/manga/{manga_id}/feed", {
        "translatedLanguage[]": [lang] if lang else None,
        "order[chapter]": "desc" if newest else "asc",
        "limit": max(1, min(limit, 100)),
        "contentRating[]": _ALL_RATINGS,
        "includeExternalUrl": 0,
    })
    return d.get("data", []) or [], int(d.get("total") or 0)


def _declared_languages(m: dict) -> list[str]:
    """Every language MangaDex says this title has, straight off the manga
    object. Authoritative and unpaged — unlike sampling the feed.

    _chapters_languages reads ONE ascending page of <=100 chapters, so a long
    series reports only whatever languages happen to appear near chapter 1.
    Measured 2026-08-05 on Omniscient Reader: the title declares 19 languages,
    the sampled page saw 5, and it silently dropped en-adjacent ones like es,
    it, ru, ar and th. Owner hit exactly this — a title he could read in
    English came back as "Korean and Portuguese only".
    """
    a = (m or {}).get("attributes") or {}
    langs = a.get("availableTranslatedLanguages") or []
    return sorted({str(x) for x in langs if x})


def _chapters_languages(manga_id: str, limit: int = 100) -> tuple[list[str], int]:
    """Return the set of distinct translated languages this manga actually
    has chapters in (sorted), plus the total chapter count. Used to tell
    the user "this manhwa has [ko, es, fr] chapters, no English" instead
    of silently shipping a Hindi/Spanish/etc. file.

    Uses the same /feed endpoint as `_chapters` but pages through every
    language (lang=""), capped at `limit` to keep the call bounded. The
    cap is per-page; MangaDex returns 100 per page by default."""
    d = _get(f"/manga/{manga_id}/feed", {
        "order[chapter]": "asc",
        "limit": max(1, min(limit, 100)),
        "contentRating[]": _ALL_RATINGS,
        "includeExternalUrl": 0,
    })
    langs: set[str] = set()
    for c in d.get("data", []) or []:
        code = (c.get("attributes", {}) or {}).get("translatedLanguage")
        if code:
            langs.add(code)
    return sorted(langs), int(d.get("total") or 0)


async def manga_chapters_fn(args, *, ctx=None):
    title = (args.get("title") or "").strip()
    if not title:
        return "❌ title is required"
    lang = (args.get("language") or "en").strip()
    limit = int(args.get("limit") or 15)
    newest = bool(args.get("newest"))
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"
    try:
        m = await asyncio.to_thread(_resolve, title, type_filter, lang)
        if not m:
            return f"❌ no {type_filter} found matching {title!r}"
        chs, total = await asyncio.to_thread(
            _chapters, m["id"], lang, limit, newest)
        if not chs and lang:
            # No English (or other requested lang). Don't silently widen to
            # "any" — that made Zara ship a Hindi/Spanish/etc. file when
            # asked for English. List the actual languages instead.
            # Prefer what the title DECLARES; only sample the feed if the
            # field is missing, since sampling under-reports badly.
            alt_langs = _declared_languages(m)
            if not alt_langs:
                alt_langs, _ = await asyncio.to_thread(
                    _chapters_languages, m["id"])
            name = _title_of(m)
            if not alt_langs:
                return (f"📚 **{name}** — found it, but MangaDex has no "
                        f"readable chapters uploaded.\n{_READER}{m['id']}")
            langs = ", ".join(sorted(alt_langs))
            _note = await asyncio.to_thread(_official_english_note, name) if lang == "en" else ""
            return (f"📚 **{name}** — MangaDex pe '{lang}' ke chapters nahi "
                    f"hain. Available languages: {langs}. "
                    f"Pass `language=<code>` (e.g. `language=ko`) for one "
                    f"of those.\n{_READER}{m['id']}" + _note)
    except Exception as e:
        return f"❌ chapter lookup failed: {e}"

    name = _title_of(m)
    if not chs:
        return (f"📚 **{name}** — found it, but MangaDex has no readable "
                f"chapters uploaded.\n{_READER}{m['id']}")

    lines = [f"📚 **{name}** — {total} chapter(s)"
             f" in {lang}",
             f"{_READER}{m['id']}", ""]
    for c in chs:
        a = c.get("attributes", {}) or {}
        num = a.get("chapter")
        vol = a.get("volume")
        # A oneshot has no chapter number at all (Oyasumi Nini-chan is one).
        label = f"Ch. {num}" if num else "Oneshot"
        if vol:
            label = f"Vol. {vol} {label}"
        ct = a.get("title")
        if ct:
            label += f" — {ct}"
        pages = a.get("pages")
        if pages:
            label += f" ({pages}p)"
        lines.append(f"  {label}\n    {_CHAPTER_READER}{c.get('id','')}")
    if total > len(chs):
        lines.append(f"\n  …{total - len(chs)} more, see the title page above.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# popular
# ---------------------------------------------------------------------------
_POPULAR_ORDERS = {
    "popular": ("order[followedCount]", "desc"),
    "top": ("order[rating]", "desc"),
    "latest": ("order[latestUploadedChapter]", "desc"),
    "newest": ("order[createdAt]", "desc"),
}


async def manga_popular_fn(args, *, ctx=None):
    kind = (args.get("kind") or "popular").strip().lower()
    if kind not in _POPULAR_ORDERS:
        kind = "popular"
    limit = int(args.get("limit") or 10)
    key, direction = _POPULAR_ORDERS[kind]
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"
    params: dict = {
        key: direction,
        "limit": max(1, min(limit, 30)),
        "contentRating[]": _SAFE_RATINGS,
        "hasAvailableChapters": "true",
    }
    if type_filter != "any":
        try:
            params.update(await asyncio.to_thread(_type_params, type_filter))
        except TypeFilterUnavailable as e:
            return f"❌ can't filter by type={type_filter!r}: {e}"
        except Exception as e:
            return f"❌ manga type filter failed: {e}"
    try:
        d = await asyncio.to_thread(_get, "/manga", params)
    except Exception as e:
        return f"❌ manga lookup failed: {e}"
    items = d.get("data", []) or []
    if not items:
        return "❌ mangadex returned nothing for that"
    stats = await asyncio.to_thread(_stats_for, [m["id"] for m in items])
    header = {"popular": f"📚 Most followed {type_filter if type_filter != 'any' else 'manga'}:",
              "top":     f"📚 Top-rated {type_filter if type_filter != 'any' else 'manga'}:",
              "latest":  f"📚 Recently updated {type_filter if type_filter != 'any' else 'manga'}:",
              "newest":  f"📚 Newest {type_filter if type_filter != 'any' else 'manga'}:"}[kind]
    return _render(items, header, stats)


# ---------------------------------------------------------------------------
# tags + discover
# ---------------------------------------------------------------------------
_tag_cache: dict[str, str] = {}


def _tag_map() -> dict[str, str]:
    """{lowercased tag name: uuid}. Cached — the list changes about never."""
    global _tag_cache
    if _tag_cache:
        return _tag_cache
    d = _get("/manga/tag", {})
    out = {}
    for t in d.get("data", []) or []:
        name = _pick_lang((t.get("attributes", {}) or {}).get("name"))
        if name:
            out[name.lower()] = t["id"]
    _tag_cache = out
    return out


class TypeFilterUnavailable(RuntimeError):
    """A non-'any' type was requested but could not be turned into a real
    MangaDex constraint. Raised rather than swallowed so the caller reports
    an honest failure instead of returning unfiltered results under a
    "(manhwa)" header — the exact silent-success bug this replaced."""


def _type_params(type_arg: str, tmap: dict[str, str] | None = None) -> dict:
    """Resolve a user-facing `type` arg to MangaDex query params.

    Returns a dict to merge into the request params, e.g.
    ``{"originalLanguage[]": ["ko"]}`` for manhwa. ``any`` returns ``{}``.

    Raises :class:`TypeFilterUnavailable` when a real filter was asked for
    but no constraint could be built (unknown type, or a format tag that
    MangaDex no longer publishes). Never returns an empty dict for a
    non-'any' type — an empty dict means "no filter", and silently not
    filtering is what made `type=manhwa` a no-op before.
    """
    t = (type_arg or "any").strip().lower()
    if t == "any":
        return {}
    spec = _TYPE_FILTERS.get(t)
    if spec is None:
        raise TypeFilterUnavailable(f"unknown type {type_arg!r}")

    params: dict = {}
    if spec["langs"]:
        params["originalLanguage[]"] = list(spec["langs"])

    if spec["tags"]:
        tmap = _tag_map() if tmap is None else tmap
        ids = [tmap[n.lower()] for n in spec["tags"] if n.lower() in tmap]
        missing = [n for n in spec["tags"] if n.lower() not in tmap]
        if missing:
            # Don't quietly drop the format constraint. If the origin
            # language still pins the result set (webtoon -> ko) we can
            # carry on; if it was the ONLY constraint (long), we cannot.
            logger.warning("manga type=%s: MangaDex has no tag(s) %s",
                           t, missing)
            if not params:
                raise TypeFilterUnavailable(
                    f"MangaDex no longer publishes the tag(s) "
                    f"{', '.join(missing)} needed for type={t!r}")
        if ids:
            params["includedTags[]"] = ids

    if not params:
        raise TypeFilterUnavailable(f"no usable filter for type={t!r}")
    return params


async def manga_discover_fn(args, *, ctx=None):
    tags = args.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    demo = (args.get("demographic") or "").strip().lower()
    status = (args.get("status") or "").strip().lower()
    year = args.get("year")
    sort = (args.get("sort") or "top").strip().lower()
    limit = int(args.get("limit") or 10)
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"

    params: dict = {
        "limit": max(1, min(limit, 30)),
        "contentRating[]": _SAFE_RATINGS,
        "hasAvailableChapters": "true",
    }
    key, direction = _POPULAR_ORDERS.get(sort, _POPULAR_ORDERS["top"])
    params[key] = direction

    try:
        # Resolve user-supplied tags into includedTags[], then merge the
        # type filter on top. The type contributes originalLanguage[] (for
        # manhwa/manhua/manga) and/or its own format tag (webtoon/long),
        # so a search for type=manhwa tags=["romance"] becomes
        # originalLanguage[]=ko + includedTags[]=[romance-uuid] — Korean
        # romance only. MangaDex ANDs both.
        tmap = await asyncio.to_thread(_tag_map)
        ids, unknown = [], []
        for t in tags:
            tid = tmap.get(str(t).strip().lower())
            (ids.append(tid) if tid else unknown.append(str(t)))
        if unknown and not ids and type_filter == "any":
            near = ", ".join(sorted(tmap)[:12])
            return (f"❌ unknown tag(s): {', '.join(unknown)}. "
                    f"MangaDex uses a fixed set of {len(tmap)}, e.g. {near}")
        if type_filter != "any":
            try:
                tp = _type_params(type_filter, tmap)
            except TypeFilterUnavailable as e:
                return f"❌ can't filter by type={type_filter!r}: {e}"
            for tid in tp.pop("includedTags[]", []):
                if tid not in ids:
                    ids.append(tid)
            params.update(tp)
        if ids:
            params["includedTags[]"] = ids
        if demo:
            params["publicationDemographic[]"] = [demo]
        if status:
            params["status[]"] = [status]
        if year:
            params["year"] = int(year)
        d = await asyncio.to_thread(_get, "/manga", params)
    except Exception as e:
        return f"❌ manga discover failed: {e}"

    items = d.get("data", []) or []
    if not items:
        return "❌ nothing matched those filters — try fewer of them"
    stats = await asyncio.to_thread(_stats_for, [m["id"] for m in items])
    type_label = type_filter if type_filter != "any" else ""
    desc = ", ".join(filter(None, [
        "/".join(str(t) for t in tags) if tags else "",
        type_label,
        demo, status, str(year) if year else ""]))
    return _render(items, f"📚 Manga{' — ' + desc if desc else ''}:", stats)


# ---------------------------------------------------------------------------
# random
# ---------------------------------------------------------------------------
def _random_from_list(included_ids: list[str], extra: dict) -> Optional[dict]:
    """Pick one random manga from the /manga list endpoint.

    Stand-in for /manga/random when the filter includes originalLanguage[]
    (which /manga/random rejects with a 400). Asks for the total first so
    the offset spans the whole matching set rather than always sampling
    the first page. Returns None when nothing matches.
    """
    import random as _random

    base: dict = {"contentRating[]": _SAFE_RATINGS,
                  "hasAvailableChapters": "true", **extra}
    if included_ids:
        base["includedTags[]"] = included_ids

    head = _get("/manga", {**base, "limit": 1})
    total = int(head.get("total") or 0)
    if total <= 0:
        return None
    # MangaDex caps offset+limit at 10_000; stay inside it.
    span = min(total, 10_000 - 1)
    offset = _random.randrange(span)
    d = _get("/manga", {**base, "limit": 1, "offset": offset})
    rows = d.get("data") or []
    if rows:
        return rows[0]
    # Offset raced past the end (the set shrank between calls) — take the
    # first row rather than reporting a spurious "nothing matched".
    rows = (_get("/manga", {**base, "limit": 1}).get("data") or [])
    return rows[0] if rows else None


async def manga_random_fn(args, *, ctx=None):
    tag = (args.get("tag") or "").strip()
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"
    try:
        # Resolve both the user tag and the implicit type filter. Tags go
        # into one includedTags[] list (MangaDex ANDs them); the type may
        # also contribute originalLanguage[].
        included_ids: list[str] = []
        extra: dict = {}
        if tag or type_filter != "any":
            tmap = await asyncio.to_thread(_tag_map)
        else:
            tmap = {}
        if tag:
            tid = tmap.get(tag.lower())
            if not tid:
                return (f"❌ unknown tag {tag!r}. MangaDex uses a fixed set of "
                        f"{len(tmap)}, e.g. {', '.join(sorted(tmap)[:12])}")
            included_ids.append(tid)
        if type_filter != "any":
            try:
                extra = _type_params(type_filter, tmap)
            except TypeFilterUnavailable as e:
                return f"❌ can't filter by type={type_filter!r}: {e}"
            for tid in extra.pop("includedTags[]", []):
                if tid not in included_ids:
                    included_ids.append(tid)
        if extra:
            # /manga/random does NOT accept originalLanguage — it 400s with
            # "The property originalLanguage is not defined and the
            # definition does not allow additional properties". So for any
            # origin-scoped type (manhwa/manhua/manga/webtoon) we roll our
            # own random: page the /manga list with a random offset and
            # pick one row. Verify before "simplifying" this back:
            #   curl -s -o /dev/null -w '%{http_code}\n' \
            #     'https://api.mangadex.org/manga/random?originalLanguage[]=ko'
            m = await asyncio.to_thread(
                _random_from_list, included_ids, extra)
            if m is None:
                return (f"❌ nothing to pick from for type={type_filter!r}"
                        + (f" + tag {tag!r}" if tag else ""))
            d = {"data": m}
        elif included_ids:
            d = await asyncio.to_thread(_get, "/manga/random", {
                "contentRating[]": _SAFE_RATINGS,
                "includedTags[]": included_ids})
        else:
            d = await asyncio.to_thread(_get, "/manga/random",
                                        {"contentRating[]": _SAFE_RATINGS})
    except Exception as e:
        return f"❌ random manga failed: {e}"
    m = d.get("data")
    if not m:
        return "❌ mangadex returned no pick"
    stats = await asyncio.to_thread(_stats_for, [m["id"]])
    type_label = type_filter if type_filter != "any" else ""
    header = f"🎲 Random pick ({type_label}):" if type_label else "🎲 Random pick:"
    return _render([m], header, stats)


# ---------------------------------------------------------------------------
# reading list
# ---------------------------------------------------------------------------
def _load_readlist() -> list[dict]:
    p = _readlist_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8")) or []
    except Exception as e:
        logger.warning("readlist unreadable: %s", e)
        return []


def _save_readlist(items: list[dict]) -> None:
    p = _readlist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(items, ensure_ascii=False, indent=2),
                 encoding="utf-8")


async def manga_readlist_fn(args, *, ctx=None):
    action = (args.get("action") or "list").strip().lower()
    title = (args.get("title") or "").strip()
    note = (args.get("note") or "").strip()
    items = await asyncio.to_thread(_load_readlist)

    if action == "list":
        if not items:
            return "📚 Reading list is empty."
        lines = ["📚 Reading list:"]
        for i, it in enumerate(items, 1):
            line = f"  {i}. {it.get('title', '?')}"
            if it.get("note"):
                line += f" — {it['note']}"
            if it.get("url"):
                line += f"\n     {it['url']}"
            lines.append(line)
        return "\n".join(lines)

    if not title:
        return f"❌ title is required to {action}"

    if action == "add":
        # Normalise against MangaDex so "nini chan" is stored under its real
        # title and with a link -- same rule anime_watchlist uses.
        url, resolved = "", title
        try:
            m = await asyncio.to_thread(_resolve, title)
            if m:
                resolved, url = _title_of(m), _READER + m["id"]
        except Exception as e:
            logger.warning("readlist add: could not resolve %r: %s", title, e)
        if any(it.get("title", "").lower() == resolved.lower() for it in items):
            return f"📚 “{resolved}” is already on the list."
        items.append({"title": resolved, "note": note, "url": url,
                      "added": time.strftime("%Y-%m-%d")})
        await asyncio.to_thread(_save_readlist, items)
        return f"📚 Added “{resolved}” to the reading list ({len(items)} total)."

    if action == "remove":
        low = title.lower()
        keep = [it for it in items if low not in it.get("title", "").lower()]
        if len(keep) == len(items):
            return f"❌ nothing on the list matches {title!r}"
        await asyncio.to_thread(_save_readlist, keep)
        removed = len(items) - len(keep)
        return f"📚 Removed {removed} entr{'y' if removed == 1 else 'ies'} ({len(keep)} left)."

    return f"❌ unknown action {action!r} — use list, add or remove"


# ---------------------------------------------------------------------------
# download — fetch a chapter's pages and package them as a readable file
# ---------------------------------------------------------------------------
# MangaDex's official "at-home" endpoint hands out a CDN base URL plus the page
# filenames for a chapter. This is the documented read path their own reader
# uses, not scraping. Measured on an 87-page oneshot: ~107KB/page in data-saver,
# ~11s for the whole chapter at 4 workers, ~9MB total.
_PAGE_WORKERS = 4
_PAGE_TIMEOUT = 30
# Telegram would accept far more (this account is a user session, not a bot),
# but a manga chapter that lands above this is almost always a mis-picked
# multi-volume entry, and Owner's phone has to open it.
_MAX_FILE_MB = 45


def _download_dir() -> Path:
    base = os.environ.get("AGENT_DATA_DIR") or "/tmp"
    d = Path(base) / "manga_downloads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_name(text: str) -> str:
    keep = "".join(c if (c.isalnum() or c in " -_.") else "_" for c in text)
    return " ".join(keep.split())[:80].strip() or "manga"


def _at_home(chapter_id: str, saver: bool) -> tuple[str, list[str]]:
    """(base url for the pages, ordered page URLs) for one chapter."""
    d = _get(f"/at-home/server/{chapter_id}", {})
    base = d.get("baseUrl") or ""
    ch = d.get("chapter") or {}
    h = ch.get("hash") or ""
    names = ch.get("dataSaver" if saver else "data") or []
    if not (base and h and names):
        raise RuntimeError("mangadex returned no pages for that chapter")
    seg = "data-saver" if saver else "data"
    return base, [f"{base}/{seg}/{h}/{n}" for n in names]


def _fetch_pages(urls: list[str]) -> list[bytes]:
    """Download every page, in order. Raises if any page is missing -- a
    manga file with holes in it is worse than an honest failure."""
    from concurrent.futures import ThreadPoolExecutor
    try:
        from utils.dns_fallback import ensure_resolvable
        ensure_resolvable(urls[0].split("/")[2])
    except Exception:
        pass

    def one(u: str) -> bytes:
        last = None
        for attempt in range(3):
            try:
                r = requests.get(u, headers=_HEADERS, timeout=_PAGE_TIMEOUT)
                if r.status_code == 200 and r.content:
                    return r.content
                last = RuntimeError(f"HTTP {r.status_code}")
            except Exception as e:
                last = e
            time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"page failed after 3 tries: {last}")

    with ThreadPoolExecutor(_PAGE_WORKERS) as ex:
        return list(ex.map(one, urls))


def _write_cbz(pages: list[bytes], out: Path) -> Path:
    import zipfile
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for i, blob in enumerate(pages, 1):
            z.writestr(f"{i:03d}.jpg", blob)
    return out


def _write_pdf(pages: list[bytes], out: Path) -> Path:
    """One page per image. Pillow only writes RGB/L to PDF, and it keeps the
    JPEG data for L/RGB inputs, so an already-compressed manga page does not
    balloon."""
    import io
    from PIL import Image
    ims = []
    for blob in pages:
        im = Image.open(io.BytesIO(blob))
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        ims.append(im)
    if not ims:
        raise RuntimeError("no pages to write")
    ims[0].save(out, "PDF", save_all=True, append_images=ims[1:], resolution=100)
    for im in ims:
        im.close()
    return out


def _pick_chapter(chapters: list[dict], wanted: Optional[str]) -> Optional[dict]:
    if not chapters:
        return None
    if wanted is None or str(wanted).strip() == "":
        return chapters[0]
    w = str(wanted).strip().lstrip("cC").lstrip("hH").strip(". ")
    for c in chapters:
        num = (c.get("attributes", {}) or {}).get("chapter")
        if num and str(num).strip() == w:
            return c
    # A float-ish match ("7" vs "7.0") is still the chapter he meant.
    try:
        wf = float(w)
        for c in chapters:
            num = (c.get("attributes", {}) or {}).get("chapter")
            if num is not None:
                try:
                    if float(num) == wf:
                        return c
                except ValueError:
                    continue
    except ValueError:
        pass
    return None


async def manga_download_fn(args, *, ctx=None):
    """Download a chapter and SEND it to the chat directly.

    Sends rather than returning a path, matching portfolio_analytics: a
    'now call send_file' second step is exactly where these flows break.
    """
    title = (args.get("title") or "").strip()
    if not title:
        return "❌ title is required"
    wanted = args.get("chapter")
    fmt = (args.get("format") or "pdf").strip().lower()
    if fmt not in ("pdf", "cbz"):
        fmt = "pdf"
    hq = bool(args.get("hq"))
    lang = (args.get("language") or "en").strip()
    type_filter = (args.get("type") or "any").strip().lower()
    if type_filter not in _VALID_TYPES:
        type_filter = "any"

    try:
        m = await asyncio.to_thread(_resolve, title, type_filter if type_filter != "any" else None)
        if not m:
            return f"❌ no manga found matching {title!r}"
        chs, total = await asyncio.to_thread(_chapters, m["id"], lang, 100, False)
        if not chs and lang:
            # Explicit fallback: don't widen to "any language" silently — that
            # is how a manhwa request lands him a Hindi/Spanish/etc. chapter
            # in the chat. Tell him what languages ARE available so he can
            # pick one.
            alt_langs, _ = await asyncio.to_thread(
                _chapters_languages, m["id"])
            if not alt_langs:
                name_ = _title_of(m)
                alt = await asyncio.to_thread(_mu_search, name_, 3)
                if alt:
                    return (f"❌ “{name_}” MangaDex pe readable chapters nahi hain — "
                            f"file nahi bhej sakti.\n\nMangaUpdates pe mila:\n"
                            + "\n".join(_mu_line(a) for a in alt[:2])
                            + await asyncio.to_thread(_official_english_note, name_))
                return (f"❌ found “{name_}” but MangaDex has no readable "
                        f"chapters for it — nothing to send.")
            langs = ", ".join(sorted(alt_langs))
            _name = _title_of(m)
            return (f"❌ “{_name}” ke English chapters MangaDex pe nahi hain. "
                    f"Available languages: {langs}. "
                    f"Pass `language=<code>` (e.g. `language=ko` for Korean, "
                    f"`language=es` for Spanish) to download in one of those."
                    + await asyncio.to_thread(_official_english_note, _name))
        if not chs:
            # Shouldn't reach here (lang="" fallback is removed above), but
            # keep a guard so a future regression doesn't silently ship
            # some other language.
            name_ = _title_of(m)
            alt = await asyncio.to_thread(_mu_search, name_, 3)
            if alt:
                return (f"❌ “{name_}” MangaDex pe readable chapters nahi hain — "
                        f"file nahi bhej sakti.\n\nMangaUpdates pe mila:\n"
                        + "\n".join(_mu_line(a) for a in alt[:2])
                        + await asyncio.to_thread(_official_english_note, name_))
            return (f"❌ found “{name_}” but MangaDex has no readable "
                    f"chapters for it — nothing to send.")
        ch = _pick_chapter(chs, wanted)
        if ch is None:
            have = [str((c.get("attributes", {}) or {}).get("chapter"))
                    for c in chs[:12] if (c.get("attributes", {}) or {}).get("chapter")]
            return (f"❌ “{_title_of(m)}” has no chapter {wanted!r}. "
                    f"Available: {', '.join(have) or 'oneshot only'}")
        base, urls = await asyncio.to_thread(_at_home, ch["id"], not hq)
        pages = await asyncio.to_thread(_fetch_pages, urls)
    except Exception as e:
        return f"❌ manga download failed: {e}"

    name = _title_of(m)
    num = (ch.get("attributes", {}) or {}).get("chapter")
    label = f"Ch{num}" if num else "Oneshot"
    out = _download_dir() / f"{_safe_name(name)} - {label}.{fmt}"

    try:
        if fmt == "cbz":
            await asyncio.to_thread(_write_cbz, pages, out)
        else:
            await asyncio.to_thread(_write_pdf, pages, out)
    except Exception as e:
        return f"❌ could not build the {fmt.upper()}: {e}"

    size_mb = out.stat().st_size / (1024 * 1024)
    link = f"{_READER}{m['id']}"
    if size_mb > _MAX_FILE_MB:
        out.unlink(missing_ok=True)
        return (f"❌ that chapter came to {size_mb:.0f}MB, too big to send. "
                f"Read it here instead: {link}")

    # No MangaDex URL here on purpose: he asked for the file, and a link
    # next to the thing itself is just noise. `link` is still used above for
    # the too-big-to-send case, where there is no file to hand him.
    caption = f"📚 {name} — {label} ({len(pages)} pages)"

    # Send it. Falling back to the path keeps the work visible if the send
    # fails, rather than reporting success for a file that never arrived.
    if ctx is None or getattr(ctx, "chat_id", None) is None:
        return f"📚 Built {out.name} ({size_mb:.1f}MB, {len(pages)} pages) → {out}"
    try:
        import importlib
        client = getattr(importlib.import_module("core.android_agent"),
                         "telethon_client", None)
        if client is None:
            return f"📚 Built {out.name} ({size_mb:.1f}MB) but no Telegram client → {out}"
        await client.send_file(ctx.chat_id, str(out), caption=caption,
                               force_document=True)
        return (f"sent “{name}” {label} as {fmt.upper()} "
                f"({len(pages)} pages, {size_mb:.1f}MB) ✅")
    except Exception as e:
        return (f"📚 Built {out.name} ({size_mb:.1f}MB) but the send failed: "
                f"{type(e).__name__}: {e} — file is at {out}")


# ---------------------------------------------------------------------------
# anime -> manga bridge
# ---------------------------------------------------------------------------
_RELATIONS_Q = """
query ($search: String) {
  Media(search: $search, type: ANIME) {
    id
    title { romaji english }
    episodes
    status
    siteUrl
    relations {
      edges {
        relationType
        node { id type format chapters volumes status
               title { romaji english } siteUrl }
      }
    }
  }
}
"""

# A manga the anime was adapted FROM is what he wants to keep reading. ALTERNATIVE
# (a spin-off, a different serialisation) is a weaker but usable fallback.
_SOURCE_RELATIONS = ("SOURCE", "ADAPTATION", "PARENT", "ALTERNATIVE")


def _anime_source_manga(anime_title: str) -> tuple[Optional[dict], Optional[dict]]:
    """(anime node, best source-manga node) from AniList. Either may be None."""
    from tools.anime_tools import _gql
    # _gql already unwraps the GraphQL envelope and returns payload["data"],
    # so Media hangs off the top level -- unwrapping twice found nothing.
    data = _gql(_RELATIONS_Q, {"search": anime_title})
    media = data.get("Media")
    if not media:
        return None, None
    best, best_rank = None, len(_SOURCE_RELATIONS)
    for edge in ((media.get("relations") or {}).get("edges") or []):
        node = edge.get("node") or {}
        if node.get("type") != "MANGA":
            continue
        rel = edge.get("relationType") or ""
        rank = _SOURCE_RELATIONS.index(rel) if rel in _SOURCE_RELATIONS else len(_SOURCE_RELATIONS)
        if rank < best_rank:
            best, best_rank = node, rank
    return media, best


def _node_title(node: dict) -> str:
    t = node.get("title") or {}
    return t.get("english") or t.get("romaji") or ""


async def manga_for_anime_fn(args, *, ctx=None):
    anime = (args.get("anime") or args.get("title") or "").strip()
    if not anime:
        return "❌ anime title is required"
    try:
        media, src = await asyncio.to_thread(_anime_source_manga, anime)
    except Exception as e:
        # AniList answers an unmatched single-Media search with HTTP 404, which
        # _gql raises -- that is "not found", not a broken tool.
        if "404" in str(e):
            return f"❌ no anime found matching {anime!r}"
        return f"❌ could not look that anime up: {e}"
    if not media:
        return f"❌ no anime found matching {anime!r}"

    aname = _node_title(media) or anime
    eps = media.get("episodes")
    if not src:
        return (f"📺 **{aname}** — AniList lists no manga it was adapted from "
                f"(it may be an original anime).\n{media.get('siteUrl', '')}")

    mname = _node_title(src)
    chapters = src.get("chapters")
    lines = [f"📺 **{aname}**"
             f"{f' — {eps} episodes' if eps else ''}",
             f"📚 Manga: **{mname}**"
             f"{f' — {chapters} chapters' if chapters else ''}"
             f"{' (still running)' if src.get('status') == 'RELEASING' else ''}"]

    # Now find it somewhere he can actually read it.
    try:
        m = await asyncio.to_thread(_resolve, mname)
    except Exception as e:
        m = None
        logger.warning("manga_for_anime: mangadex lookup failed: %s", e)
    if m:
        try:
            _chs, total = await asyncio.to_thread(_chapters, m["id"], "en", 1, False)
        except Exception:
            total = 0
        lines.append(f"   {total} chapter(s) readable on MangaDex: {_READER}{m['id']}")
        lines.append(f"   → ask me to send any chapter and I'll get you the file.")
    else:
        lines.append(f"   (not on MangaDex under that name — {src.get('siteUrl', '')})")

    if eps and chapters:
        lines.append("")
        lines.append(f"   The anime covers {eps} episodes of a {chapters}-chapter "
                     f"manga, but neither API says which chapter it stopped at — "
                     f"I'd have to check per-episode notes to tell you exactly "
                     f"where to pick up.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# cross-source lookup
# ---------------------------------------------------------------------------
async def manga_lookup_fn(args, *, ctx=None):
    """Search both catalogues. MangaDex answers 'can I read it here',
    MangaUpdates answers 'does it exist at all' — which is the question that
    was going unanswered when MangaDex came back empty."""
    q = (args.get("title") or args.get("query") or "").strip()
    if not q:
        return "❌ kaunsa manga? naam bata"

    dex, mu = [], []
    try:
        dex = await asyncio.to_thread(_search, q, 3)
    except Exception as e:  # noqa: BLE001
        logger.debug("manga_lookup: mangadex failed: %s", e)
    try:
        mu = await asyncio.to_thread(_mu_search, q, 4)
    except Exception as e:  # noqa: BLE001
        logger.debug("manga_lookup: mangaupdates failed: %s", e)

    if not dex and not mu:
        return f"❌ {q!r} kisi bhi source pe nahi mila"

    out = []
    if dex:
        out.append("📗 MangaDex (yahan se file bhej sakti hoon):")
        for m in dex[:3]:
            out.append(f"• {_title_of(m)}")
    else:
        out.append("📗 MangaDex: kuch nahi mila")
    if mu:
        out.append("\n📕 MangaUpdates (info only, file nahi):")
        for r in mu[:3]:
            out.append(_mu_line(r))
    return "\n".join(out)



# 2026-11-07: Owner said send the manga for that new video. Zara had no way to know which videos the factory made, web-
# searched the whole sentence and gave up. This lists them so "that video" maps
# to a real series + chapter for manga_download.
_FACTORY_DB = "/home/user/storage/shorts-factory/data/jobs.db"
_FACTORY_JOBS = "/home/user/storage/shorts-factory/data/jobs"


def factory_manga_videos_fn(args, *, ctx=None):
    import json as _json, os as _os, re as _re, sqlite3 as _sq, time as _t
    q = str((args or {}).get("query") or "").lower()
    words = [w for w in _re.findall(r"[a-z0-9]+", q) if len(w) > 2]
    try:
        con = _sq.connect(f"file:{_FACTORY_DB}?mode=ro", uri=True)
        rows = con.execute("select id, status, updated_at from jobs where status in ('ready','posted') "
                           "order by updated_at desc limit 80").fetchall()
    except Exception as e:  # noqa: BLE001
        return f"[error] factory jobs not readable: {type(e).__name__}"
    out = []
    for jid, status, ts in rows:
        try:
            src = _json.load(open(_os.path.join(_FACTORY_JOBS, jid, "source.json")))
            meta = _json.load(open(_os.path.join(_FACTORY_JOBS, jid, "meta.json")))
        except Exception:
            continue
        series = src.get("series")
        if not series:
            continue
        hay = f"{series} {meta.get('title', '')} {meta.get('description', '')}".lower()
        score = sum(w in hay for w in words)
        out.append((score, ts, f"{series} | ch {src.get('chapter')} | {status} | "
                               f"{_t.strftime('%d %b %H:%M', _t.localtime(ts))} | {meta.get('title', '')[:90]}"))
    if not out:
        return "The factory has no finished manga videos."
    out.sort(key=lambda x: (-x[0], -x[1]))
    head = ("Manga videos the factory made, best match first (series | chapter | status | when | title). "
            "To send the manga itself, call manga_download with the series name and chapter.")
    return head + "\n" + "\n".join(line for _, _, line in out[:15])
