"""
web_utils.py — Web pipeline: fetch, HTML→Markdown, DuckDuckGo search,
               Ollama-based summarisation.
"""
import logging
import os
import re
import time
from typing import Dict
from urllib.parse import urlparse

import requests

from core.config import (
    OLLAMA_URL, WEB_FETCH_MAX_BYTES, WEB_FETCH_MAX_CHARS,
    WEB_CACHE_TTL, WEB_PREAPPROVED, WEB_SUMMARIZE_MODEL, MODEL,
)

logger   = logging.getLogger(__name__)
_web_cache: Dict[str, tuple] = {}   # url -> (timestamp, content)


# ── HTML → Markdown ───────────────────────────────────────────────────────────
def _html_to_markdown(html: str) -> str:
    html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style[^>]*>.*?</style>",  "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<[^>]* style="[^"]*display\s*:\s*none[^"]*"[^>]*>.*?</[^>]+>', "", html, flags=re.DOTALL | re.IGNORECASE)
    for i in range(6, 0, -1):
        html = re.sub(rf"<h{i}[^>]*>(.*?)</h{i}>", r"\n" + "#" * i + r" \1\n", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r"[\2](\1)", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<(b|strong)[^>]*>(.*?)</\1>", r"**\2**", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<(i|em)[^>]*>(.*?)</\1>",    r"*\2*",   html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<code[^>]*>(.*?)</code>",     r"`\1`",   html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<pre[^>]*>(.*?)</pre>",   r"```\n\1\n```\n", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<li[^>]*>(.*?)</li>",         r"\n- \1", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<p[^>]*>",  "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"</p>",      "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"<[^>]+>", "", html)
    html = (html.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                .replace("&quot;", '"').replace("&#39;", "'").replace("&nbsp;", " "))
    html = re.sub(r"\n{3,}", "\n\n", html)
    html = re.sub(r" {2,}", " ", html)
    return html.strip()


# ── Ollama summariser ─────────────────────────────────────────────────────────
def _summarize_with_ollama(content: str, url: str, query: str = "") -> str:
    hostname     = urlparse(url).hostname or ""
    is_preapproved = any(hostname.endswith(d) for d in WEB_PREAPPROVED)
    system = (
        "Provide a concise response based on the content. Include relevant details."
        if is_preapproved
        else "Summarize the key information from this page. Strict 125-character maximum per point."
    )
    user_msg = f"URL: {url}\n"
    if query:
        user_msg += f"User query: {query}\n"
    user_msg += f"\nContent:\n{content[:8000]}"
    
    # Try the summarization model first, then fall back to MODEL (deduped
    # so we don't call the same model twice when they're identical).
    seen_models: set = set()
    model_chain = [m for m in (WEB_SUMMARIZE_MODEL, MODEL)
                   if m and not (m in seen_models or seen_models.add(m))]
    for current_model in model_chain:
        try:
            logger.info(f"Attempting web summarization using model: {current_model}")
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": current_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user_msg},
                    ],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.3, "num_ctx": 16384},
                },
                timeout=60,
            )
            res_data = resp.json()
            if "error" in res_data:
                logger.warning(f"Ollama returned model error for {current_model}: {res_data['error']}")
                continue
            summary = res_data.get("message", {}).get("content", "").strip()
            if summary:
                return summary
        except Exception as e:
            logger.warning(f"Web summarize error with {current_model}: {e}")
            
    # Fallback to direct raw content snippet if all Ollama models fail
    return content[:2000]


# ── Full 5-layer fetch pipeline ───────────────────────────────────────────────
def web_fetch(url: str, query: str = "", summarize: bool = True) -> str:
    # ``summarize=False`` returns the cleaned page text directly without an
    # LLM pass — much faster, and the right mode for deep_research (which
    # does ONE synthesis pass over many sources instead of summarising each
    # page). Avoids the per-page model round-trip (and the long-broken
    # WEB_SUMMARIZE_MODEL=qwen2.5:0.5b 'model not found' detour).
    # Layer 1 — domain sanity check
    try:
        parsed   = urlparse(url)
        hostname = parsed.hostname or ""
        if not hostname or parsed.scheme not in ("http", "https"):
            return f"❌ Invalid URL: {url}"
    except Exception:
        return f"❌ Cannot parse URL: {url}"

    # Cache check
    now = time.time()
    if url in _web_cache:
        ts, cached = _web_cache[url]
        if now - ts < WEB_CACHE_TTL:
            return cached

    # Layer 2 — fetch
    try:
        # Security (2026-11-06): redirects are followed by hand so a public
        # page cannot bounce the fetch into localhost / private / metadata.
        from urllib.parse import urljoin as _urljoin
        from utils.url_guard import unsafe_url_reason as _bad_url
        _cur = url
        for _hop in range(6):
            resp = requests.get(
                _cur,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; OwnerAgent/1.0)"},
                stream=True,
                allow_redirects=False,
            )
            if not resp.is_redirect:
                break
            _nxt = _urljoin(_cur, resp.headers.get("location", ""))
            resp.close()
            _why = _bad_url(_nxt)
            if _why:
                return f"❌ Fetch refused: redirect to {_nxt} ({_why})"
            _cur = _nxt
        else:
            return "❌ Fetch failed: too many redirects"
        content_type = resp.headers.get("content-type", "")
        raw = b""
        for chunk in resp.iter_content(8192):
            raw += chunk
            if len(raw) > WEB_FETCH_MAX_BYTES:
                break
        resp.close()
    except Exception as e:
        return f"❌ Fetch failed: {e}"

    # Layer 3 — HTML → Markdown
    is_markdown   = "markdown" in content_type or url.endswith(".md")
    is_preapproved = any(hostname.endswith(d) for d in WEB_PREAPPROVED)
    try:
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        return "❌ Could not decode page content"

    if not is_markdown and "html" in content_type.lower():
        text = _html_to_markdown(text)

    truncated = False
    if len(text) > WEB_FETCH_MAX_CHARS:
        text      = text[:WEB_FETCH_MAX_CHARS]
        truncated = True

    # Layer 4/5 — bypass or summarise
    if not summarize or (is_preapproved and is_markdown and not truncated):
        result = f"[{url}]\n\n{text}"
    else:
        summary = _summarize_with_ollama(text, url, query)
        result  = f"[{url}]\n\n{summary}"

    if truncated:
        result += "\n\n(Note: page was truncated at 100KB)"

    _web_cache[url] = (now, result)
    return result


_SEARCH_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def _clean_xml(text: str) -> str:
    """Strip CDATA/tags/entities from an RSS field.

    Order matters: Google News `<description>` fields are ENTITY-ENCODED
    HTML (their `<a>` links arrive as `&lt;a href=…&gt;`), so we must strip
    real tags, THEN decode entities, THEN strip the now-decoded tags —
    otherwise raw `<a href="news.google.com/rss/…">` junk leaks into the
    snippet (and into the research synthesis context)."""
    text = text.replace("<![CDATA[", "").replace("]]>", "")
    text = re.sub(r"<[^>]+>", " ", text)                       # real tags
    text = (text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                .replace("&quot;", '"').replace("&#39;", "'")
                .replace("&apos;", "'").replace("&nbsp;", " "))
    text = re.sub(r"<[^>]+>", " ", text)                       # decoded tags
    return re.sub(r"\s+", " ", text).strip()


def _google_news_search(query: str, num_results: int = 5) -> list[dict]:
    """Search via the Google News RSS feed — free, no API key, and (unlike
    DuckDuckGo's html endpoint, which now 202-blocks scrapers) actually
    returns current results. Each item: title/url/source/date/snippet."""
    r = requests.get(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        headers={"User-Agent": _SEARCH_UA},
        timeout=15,
    )
    if r.status_code != 200:
        return []
    out: list[dict] = []
    for block in re.findall(r"<item>(.*?)</item>", r.text, re.DOTALL)[:num_results]:
        def grab(tag: str) -> str:
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", block, re.DOTALL)
            return _clean_xml(m.group(1)) if m else ""
        title = grab("title")
        if not title:
            continue
        src = re.search(r'<source[^>]*url="([^"]*)"[^>]*>(.*?)</source>',
                        block, re.DOTALL)
        out.append({
            "title": title,
            "url": (src.group(1) if src else ""),
            "source": (_clean_xml(src.group(2)) if src else ""),
            "date": grab("pubDate"),
            "snippet": grab("description"),
        })
    return out


def _wikipedia_search(query: str, num_results: int = 3) -> list[dict]:
    """Search English Wikipedia via the MediaWiki API — free, no key, 200s
    reliably (unlike DDG/Bing/searx, all now bot-blocked). Gives
    authoritative, evergreen grounding for general/definitional research so
    `web_search` isn't news-only. Each item: title/url/source/date/snippet."""
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query,
                "format": "json", "srlimit": num_results},
        headers={"User-Agent": "ZaraResearch/1.0 (personal assistant)"},
        timeout=15,
    )
    if r.status_code != 200:
        return []
    out: list[dict] = []
    for h in r.json().get("query", {}).get("search", []):
        title = h.get("title", "")
        if not title:
            continue
        out.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
            "source": "Wikipedia",
            "date": "",
            "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", "")).strip(),
        })
    return out


# news-intent keywords: these tip a query toward the Google News backend;
# their absence leans on Wikipedia for evergreen/definitional grounding.
_NEWS_KW = (
    "news", "latest", "today", "this week", "breaking", "update", "updates",
    "announced", "announcement", "release", "released", "launch", "launched",
    "recent", "recently", "happening", "headlines", "2026", "2025",
)


def _format_search_items(query: str, items: list[dict]) -> str:
    lines = []
    for i, it in enumerate(items, 1):
        line = f"{i}. **{it['title']}**"
        if it.get("url"):
            line += f"\n  {it['url']}"
        meta = " — ".join(x for x in (it.get("source"), it.get("date")) if x)
        if meta:
            line += f"\n  ({meta})"
        snip = it.get("snippet") or ""
        if snip and snip.lower() != it["title"].lower():
            line += f"\n  {snip[:200]}"
        lines.append(line)
    return f"🔍 Search: '{query}'\n\n" + "\n\n".join(lines)


def _ddg_search(query: str, num_results: int = 5) -> list[dict]:
    """Real general-web search via DuckDuckGo (ddgs lib). Primary backend for
    product/book/how-to queries that News+Wikipedia cannot answer. No API key."""
    try:
        from ddgs import DDGS
        out: list[dict] = []
        for r in DDGS().text(query, max_results=num_results):
            url = r.get("href", "")
            out.append({
                "title": r.get("title", "") or url,
                "url": url,
                "source": (urlparse(url).hostname or "web").replace("www.", ""),
                "date": "",
                "snippet": r.get("body", ""),
            })
        return out
    except Exception as e:
        logger.warning(f"search: ddg backend failed: {e}")
        # If DDG fails (e.g., returns HTTP 202), return empty results to allow
        # fallback to other backends in search_structured
        return []


def _brave_search(query: str, num_results: int = 5) -> list[dict]:
    """Optional premium backend: Brave Search API. Used automatically when
    BRAVE_API_KEY is set in the env (free tier ~2000 queries/mo). More reliable
    than scraping if DDG ever rate-limits. Returns [] with no key."""
    key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not key:
        return []
    r = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": num_results},
        headers={"X-Subscription-Token": key, "Accept": "application/json"},
        timeout=15)
    data = (r.json().get("web", {}) or {}).get("results", []) or []
    out: list[dict] = []
    for d in data[:num_results]:
        url = d.get("url", "")
        out.append({
            "title": d.get("title", "") or url,
            "url": url,
            "source": (urlparse(url).hostname or "web").replace("www.", ""),
            "date": "",
            "snippet": re.sub(r"<[^>]+>", "", d.get("description", "") or ""),
        })
    return out


def _web_backend(query: str, num_results: int = 5) -> list[dict]:
    """General-web results: prefer Brave (if a key is set), else the keyless
    DuckDuckGo (ddgs) backend."""
    if os.environ.get("BRAVE_API_KEY", "").strip():
        try:
            items = _brave_search(query, num_results)
            if items:
                return items
        except Exception as e:
            logger.warning(f"search: brave backend failed, using ddg: {e}")
    return _ddg_search(query, num_results)


def search_structured(query: str, num_results: int = 5) -> list[dict]:
    """Blend two free, reliable backends — Google News RSS (current events)
    and Wikipedia (authoritative/evergreen) — ordered by the query's intent,
    and return STRUCTURED items (title/url/source/date/snippet). News-y
    queries lead with headlines + a Wikipedia supplement; general queries
    lead with Wikipedia + a couple of news items. Shared by `web_search`
    (which formats this) and the MCP server (which serves it as JSON)."""
    ql = query.lower()
    is_news = any(k in ql for k in _NEWS_KW)

    news_items: list[dict] = []
    wiki_items: list[dict] = []
    try:
        news_items = _google_news_search(query, num_results)
    except Exception as e:
        logger.warning(f"search: google-news backend failed: {e}")
    try:
        # Pull fewer Wikipedia hits for news queries (just a grounding
        # supplement), more for general/definitional ones.
        wiki_items = _wikipedia_search(query, 2 if is_news else num_results)
    except Exception as e:
        logger.warning(f"search: wikipedia backend failed: {e}")

    web_items: list[dict] = []
    try:
        web_items = _web_backend(query, num_results)
    except Exception as e:
        logger.warning(f"search: ddg backend failed: {e}")

    # Real web results lead general/product/book queries; news leads news queries.
    ordered = (news_items + web_items + wiki_items) if is_news else (web_items + wiki_items + news_items)

    # De-dup by url (fallback title) preserving order, then cap.
    seen: set = set()
    items: list[dict] = []
    for it in ordered:
        key = (it.get("url") or it.get("title", "")).lower()
        if key and key not in seen:
            seen.add(key)
            items.append(it)
    return items[:num_results]


# ── Web search (Google News + Wikipedia, blended by intent) ───────────────────
def web_search(query: str, num_results: int = 5) -> str:
    """Human-readable blended search (see `search_structured`). DDG is a
    dead-weight last resort (its html endpoint 202-blocks scrapers now)."""
    items = search_structured(query, num_results)
    if items:
        return _format_search_items(query, items)

    # Fallback: the legacy DuckDuckGo html scrape (kept in case it recovers).
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0",
            "Accept":     "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=15,
        )
        titles   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*>(.*?)</a>',  r.text, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
        urls     = re.findall(r'class="result__url"[^>]*>(.*?)</(?:a|span)>',     r.text, re.DOTALL)

        results = []
        for i in range(min(num_results, len(titles))):
            title   = re.sub(r'<[^>]+>', '', titles[i]).strip()
            snippet = re.sub(r'<[^>]+>', '', snippets[i] if i < len(snippets) else '').strip()
            url_str = re.sub(r'<[^>]+>', '', urls[i]    if i < len(urls)     else '').strip()
            if title:
                results.append(f"{i+1}. **{title}**\n  {url_str}\n{snippet}")

        if not results:
            return f"❌ No results found for: {query}"
        return f"🔍 Search: '{query}'\n\n" + "\n\n".join(results)
    except Exception as e:
        return f"❌ Search failed: {str(e)}"


def perplexity_search(query: str, num_sources: int = 3) -> str:
    import requests
    import re
    import threading
    from urllib.parse import unquote
    
    # Source discovery via the live backends (Google News + Wikipedia).
    # The old DuckDuckGo html scrape here was DEAD — it now returns a 202
    # bot-challenge, so this whole tool silently failed. Reuse web_search's
    # backends instead, ordered by query intent.
    ql = query.lower()
    is_news = any(k in ql for k in _NEWS_KW)
    try:
        if is_news:
            found = _google_news_search(query, num_sources) + _wikipedia_search(query, 2)
        else:
            found = _wikipedia_search(query, num_sources) + _google_news_search(query, num_sources)
    except Exception as e:
        return f"❌ Web search failed: {e}"

    if not found:
        return f"❌ No search results found for query: '{query}'"

    sources = []
    for i, it in enumerate(found[:num_sources]):
        sources.append({
            "index": i + 1,
            "title": it.get("title", ""),
            "url": it.get("url", ""),
            "snippet": it.get("snippet", ""),
            "content": ""
        })
    
    def fetch_worker(src):
        try:
            resp = requests.get(
                src["url"],
                headers={"User-Agent": "Mozilla/5.0 (compatible; ZaraPerplexity/1.0)"},
                timeout=6,
            )
            if resp.status_code == 200:
                text = resp.text
                text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
                text = re.sub(r"<style[^>]*>.*?</style>",  "", text, flags=re.DOTALL | re.IGNORECASE)
                text = re.sub(r"<[^>]+>", "", text)
                text = re.sub(r"\s+", " ", text).strip()
                src["content"] = text[:3500]
        except Exception:
            pass
    
    threads = []
    for src in sources:
        t = threading.Thread(target=fetch_worker, args=(src,))
        t.start()
        threads.append(t)
    
    for t in threads:
        t.join(timeout=8)
    
    context_parts = []
    for src in sources:
        content = src["content"] or src["snippet"] or "No content available."
        context_parts.append(
            f"Source [{src['index']}]: {src['title']}\n"
            f"URL: {src['url']}\n"
            f"Content:\n{content}\n"
        )
    
    context_str = "\n---\n".join(context_parts)
    
    from core.config import MODEL, OLLAMA_URL
    
    system_prompt = (
        "You are Zara's deep Perplexity-style search synthesis system.\n"
        "Your task is to synthesize a highly accurate, structured, and comprehensive answer to the user's query using the provided search source content.\n"
        "Strict formatting guidelines:\n"
        "1. Use direct inline bracketed numerical citations (e.g., [1], [2]) to cite information from the sources. Place citations immediately after facts.\n"
        "2. Group related facts logically and use bullet points or numbered lists where appropriate.\n"
        "3. Do not include raw URLs in your synthesized text, only use [index] citations.\n"
        "4. Be objective, professional, and clear."
    )
    
    user_message = (
        f"User Query: '{query}'\n\n"
        f"Search Sources Content:\n"
        f"{context_str}\n\n"
        f"Synthesize the answer based ONLY on the provided sources. Cite inline using [1], [2], etc."
    )
    
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_ctx": 16384},
            },
            timeout=60,
        )
        resp.raise_for_status()
        answer = resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        return f"❌ AI Synthesis failed: {e}\n\nRaw search snippets:\n{context_str}"
    
    sources_list = ["\n**Sources:**"]
    for src in sources:
        sources_list.append(f"[{src['index']}] [{src['title']}]({src['url']})")
    
    return f"{answer}\n" + "\n".join(sources_list)
