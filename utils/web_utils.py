"""
web_utils.py — Web pipeline: fetch, HTML→Markdown, DuckDuckGo search,
               Ollama-based summarisation.
"""
import logging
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
    
    # Try the light summarization model first
    for current_model in [WEB_SUMMARIZE_MODEL, MODEL]:
        if not current_model:
            continue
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
                    "options": {"temperature": 0.3, "num_ctx": 2048},
                },
                timeout=30,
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
def web_fetch(url: str, query: str = "") -> str:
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
        resp = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; OwnerAgent/1.0)"},
            stream=True,
        )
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
    if is_preapproved and is_markdown and not truncated:
        result = f"[{url}]\n\n{text}"
    else:
        summary = _summarize_with_ollama(text, url, query)
        result  = f"[{url}]\n\n{summary}"

    if truncated:
        result += "\n\n(Note: page was truncated at 100KB)"

    _web_cache[url] = (now, result)
    return result


# ── DuckDuckGo search ─────────────────────────────────────────────────────────
def web_search(query: str, num_results: int = 5) -> str:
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
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/115.0",
    }
    try:
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=10,
        )
        r.raise_for_status()
    except Exception as e:
        return f"❌ Web search failed: {e}"
    
    titles_raw   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>',  r.text, re.DOTALL)
    snippets_raw = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
    
    if not titles_raw:
        return f"❌ No search results found for query: '{query}'"
    
    sources = []
    for i, (href, title_html) in enumerate(titles_raw[:num_sources]):
        url = href
        if "/l/?" in href:
            match = re.search(r"[?&]uddg=([^&]+)", href)
            if match:
                url = unquote(match.group(1))
        
        title = re.sub(r'<[^>]+>', '', title_html).strip()
        snippet = ""
        if i < len(snippets_raw):
            snippet = re.sub(r'<[^>]+>', '', snippets_raw[i]).strip()
        
        sources.append({
            "index": i + 1,
            "title": title,
            "url": url,
            "snippet": snippet,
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
