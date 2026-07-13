"""tools/research_tools.py — richer fetch tools on top of utils.web_utils:
book lookup (OpenLibrary, free/no-key), shopping price search, and deep
multi-source research. Each is a Skill-style fn(args, *, ctx) -> str."""
from __future__ import annotations

import logging
import re

import requests

logger = logging.getLogger(__name__)

_PRICE_RE = re.compile(r"(?:₹|Rs\.?|INR)\s?[\d][\d,]{2,}")
_SHOP_HOSTS = ("amazon.", "flipkart.", "croma.", "reliancedigital", "meesho.",
               "myntra.", "ajio.", "tatacliq.", "vijaysales.", "snapdeal.")


def book_lookup_fn(args, *, ctx=None):
    """Look up a book via OpenLibrary: author, year, rating, buy link."""
    q = str(args.get("query", "")).strip()
    if not q:
        return "❌ give a book title or author to look up"
    try:
        r = requests.get(
            "https://openlibrary.org/search.json",
            params={"q": q, "limit": 5,
                    "fields": "title,author_name,first_publish_year,"
                              "ratings_average,ratings_count,key"},
            headers={"User-Agent": "ZaraBot/1.0"}, timeout=15)
        docs = r.json().get("docs", [])
    except Exception as e:
        return f"❌ book lookup failed: {e}"
    if not docs:
        return f"📚 No books found for '{q}'."
    lines = [f"📚 Books for '{q}':\n"]
    for i, d in enumerate(docs[:5], 1):
        title = d.get("title", "?")
        authors = ", ".join(d.get("author_name", [])[:2]) or "unknown author"
        year = d.get("first_publish_year")
        rating = d.get("ratings_average")
        rtxt = f" · ⭐{rating:.1f} ({d.get('ratings_count', 0)})" if rating else ""
        ytxt = f" ({year})" if year else ""
        info = "https://openlibrary.org" + d.get("key", "")
        buy = "https://www.amazon.in/s?k=" + requests.utils.quote(title + " book")
        lines.append(f"{i}. **{title}** — {authors}{ytxt}{rtxt}\n"
                     f"   info: {info}\n   buy: {buy}")
    return "\n".join(lines)


def shop_search_fn(args, *, ctx=None):
    """Search shops for a product; return options with prices where found."""
    q = str(args.get("query", "")).strip()
    if not q:
        return "❌ give a product to search for"
    try:
        from utils.web_utils import search_structured
        items = search_structured(q + " price buy India", 6)
    except Exception as e:
        return f"❌ shop search failed: {e}"
    if not items:
        return f"🛒 No shopping results for '{q}'."
    out = [f"🛒 '{q}' — options:\n"]
    shown = 0
    for it in items:
        title = (it.get("title") or "").strip()
        url = it.get("url") or ""
        snip = it.get("snippet") or ""
        m = _PRICE_RE.search(snip) or _PRICE_RE.search(title)
        price = ("  —  " + m.group(0)) if m else ""
        shown += 1
        out.append(f"{shown}. **{title}**{price}\n   {url}")
        if shown >= 5:
            break
    return "\n".join(out)


def deep_research_fn(args, *, ctx=None):
    """Search + read the top sources and hand back the raw material so Zara
    can synthesise one grounded answer (fast: no per-page LLM pass)."""
    q = str(args.get("query", "")).strip()
    if not q:
        return "❌ give a topic or question to research"
    try:
        from utils.web_utils import search_structured, web_fetch
        items = search_structured(q, 6)
    except Exception as e:
        return f"❌ research failed: {e}"
    if not items:
        return f"🔎 No sources found for '{q}'."
    chunks, used = [], []
    for it in items:
        url = it.get("url") or ""
        if not url:
            continue
        try:
            content = web_fetch(url, q, summarize=False)
        except Exception:
            continue
        if content and not content.startswith("❌"):
            chunks.append(f"[SOURCE {len(used)+1}] {url}\n{content[:2500]}")
            used.append(url)
        if len(used) >= 3:
            break
    if not chunks:
        listing = "\n".join(f"- {it.get('title','')}: {it.get('url','')}"
                            for it in items[:5])
        return f"🔎 Couldn't open the pages. Search found:\n\n{listing}"
    srcs = "\n".join(f"- {u}" for u in used)
    return (f"🔎 Research material for '{q}' "
            f"(synthesise an answer from these, cite the sources):\n\n"
            + "\n\n".join(chunks) + f"\n\nSources:\n{srcs}")
