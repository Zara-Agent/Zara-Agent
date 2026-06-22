"""reach — native multi-platform content access ("Agent-Reach", native).

Adapted from github.com/Panniantong/Agent-Reach ("Twitter, Reddit, YouTube,
GitHub, … — one CLI, zero API fees") but built NATIVE to Zara's hard rules:
NO paid APIs, NO tokens/logins, NO external MCP brokers (the upstream needs
Exa + Jina Reader + mcporter — all skipped). Every channel here hits a FREE,
key-less public endpoint:

  - reddit      → reddit's public ``.json`` (search / subreddit / permalink)
  - hackernews  → the Algolia HN API (no key)
  - github      → api.github.com, UNAUTHENTICATED (repos / users / search)
  - youtube     → yt-dlp (metadata + auto-subtitle transcript)
  - rss         → any feed url, parsed with web_utils._clean_xml
  - web         → web_search / web_fetch (Google News + Wikipedia)

Two entrypoints, mirroring the MCP search/fetch contract:

  reach_search(query, platform=None, limit=5) → human-readable ranked items
  reach_read(url, max_chars=8000)             → readable content of one item

Like the upstream, each platform uses an ORDERED FALLBACK: try the structured
endpoint first, fall back to a plain ``web_fetch`` of the page so a channel
going dark degrades instead of dying. Everything is best-effort and surfaces
failures honestly (no silent empty results).
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from typing import List, Optional
from urllib.parse import urlparse, quote_plus

import requests

logger = logging.getLogger(__name__)

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# Platforms we can route a bare query to. ``web`` is the catch-all.
PLATFORMS = ("reddit", "hackernews", "github", "youtube", "rss", "web")

# query-prefix aliases ("reddit: foo", "gh: bar") → canonical platform
_PREFIX = {
    "reddit": "reddit", "r": "reddit",
    "hn": "hackernews", "hackernews": "hackernews",
    "github": "github", "gh": "github",
    "youtube": "youtube", "yt": "youtube",
    "rss": "rss", "feed": "rss",
    "web": "web", "google": "web",
}

# backup chain: when a platform's structured endpoint returns nothing (e.g.
# reddit now 403s key-less .json from many IPs, youtube has no key-less search
# api), fall back to a site-scoped web search so the channel still answers.
_SITE = {
    "reddit": "reddit.com",
    "hackernews": "news.ycombinator.com",
    "github": "github.com",
    "youtube": "youtube.com",
}


# ── helpers ───────────────────────────────────────────────────────────────────
def _get(url: str, *, params=None, accept_json=True, timeout=15):
    headers = {"User-Agent": _UA}
    if accept_json:
        headers["Accept"] = "application/json"
    return requests.get(url, params=params, headers=headers, timeout=timeout)


def _fmt_items(query: str, platform: str, items: List[dict]) -> str:
    """Render structured items the same shape web_utils uses."""
    if not items:
        return f"🔍 reach[{platform}] '{query}' — no results"
    lines = []
    for i, it in enumerate(items, 1):
        line = f"{i}. **{it.get('title', '(untitled)')}**"
        if it.get("url"):
            line += f"\n  {it['url']}"
        meta = " · ".join(str(x) for x in (
            it.get("source"), it.get("meta"), it.get("date")) if x)
        if meta:
            line += f"\n  ({meta})"
        snip = (it.get("snippet") or "").strip()
        if snip and snip.lower() != it.get("title", "").lower():
            line += f"\n  {snip[:220]}"
        lines.append(line)
    return f"🔍 reach[{platform}] '{query}'\n\n" + "\n\n".join(lines)


def _detect_platform(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "reddit.com" in host or "redd.it" in host:
        return "reddit"
    if "ycombinator.com" in host or "hn.algolia" in host:
        return "hackernews"
    if "github.com" in host or "raw.githubusercontent" in host:
        return "github"
    if "youtube.com" in host or "youtu.be" in host:
        return "youtube"
    return "web"


# ── reddit (public .json) ─────────────────────────────────────────────────────
def _reddit_search(query: str, limit: int) -> List[dict]:
    # reddit's key-less ``.json`` now 403s scrapers, but its RSS search feed
    # (``search.rss``) still serves an Atom feed — so we read that instead.
    from utils.web_utils import _clean_xml
    # subreddit-scoped if the query names one ("r/python …")
    sub = None
    m = re.match(r"\s*r/([A-Za-z0-9_]+)\s+(.*)", query)
    if m:
        sub, query = m.group(1), m.group(2)
    base = (f"https://www.reddit.com/r/{sub}/search.rss" if sub
            else "https://www.reddit.com/search.rss")
    params = {"q": query, "limit": limit, "sort": "relevance", "t": "year"}
    if sub:
        params["restrict_sr"] = 1
    r = _get(base, params=params, accept_json=False)
    if r.status_code != 200:
        return []
    out = []
    for block in re.findall(r"<entry\b.*?</entry>", r.text, re.DOTALL)[:limit]:
        tm = re.search(r"<title[^>]*>(.*?)</title>", block, re.DOTALL)
        lm = re.search(r'<link[^>]*href="([^"]+)"', block)
        cat = re.search(r'<category[^>]*label="([^"]+)"', block)
        cm = re.search(r"<content[^>]*>(.*?)</content>", block, re.DOTALL)
        out.append({
            "title": _clean_xml(tm.group(1)) if tm else "",
            "url": (lm.group(1) if lm else ""),
            "source": (cat.group(1) if cat else "reddit"),
            "snippet": _clean_xml(cm.group(1))[:220] if cm else "",
        })
    return [it for it in out if it["title"]]


def _reddit_read(url: str, max_chars: int) -> str:
    json_url = url.split("?")[0].rstrip("/") + ".json"
    r = _get(json_url, params={"limit": 30, "raw_json": 1})
    if r.status_code != 200:
        return ""
    data = r.json()
    if not isinstance(data, list) or not data:
        return ""
    post = data[0]["data"]["children"][0]["data"]
    parts = [f"# {post.get('title', '')}",
             f"(r/{post.get('subreddit', '')} · ▲{post.get('score', 0)})", ""]
    if post.get("selftext"):
        parts.append(post["selftext"])
    if len(data) > 1:
        parts.append("\n## Top comments")
        for child in data[1]["data"]["children"][:8]:
            c = child.get("data", {})
            body = (c.get("body") or "").strip()
            if body:
                parts.append(f"- (▲{c.get('score', 0)}) {body}")
    return "\n".join(parts)[:max_chars]


# ── hacker news (Algolia, no key) ─────────────────────────────────────────────
def _hn_search(query: str, limit: int) -> List[dict]:
    r = _get("https://hn.algolia.com/api/v1/search",
             params={"query": query, "tags": "story", "hitsPerPage": limit})
    if r.status_code != 200:
        return []
    out = []
    for h in r.json().get("hits", [])[:limit]:
        oid = h.get("objectID", "")
        out.append({
            "title": h.get("title") or h.get("story_title") or "",
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={oid}",
            "source": "Hacker News",
            "meta": f"▲{h.get('points', 0)} · {h.get('num_comments', 0)} comments",
            "date": (h.get("created_at", "") or "")[:10],
            "snippet": f"discussion: https://news.ycombinator.com/item?id={oid}",
        })
    return out


def _hn_read(url: str, max_chars: int) -> str:
    m = re.search(r"item\?id=(\d+)", url)
    if not m:
        return ""
    r = _get(f"https://hn.algolia.com/api/v1/items/{m.group(1)}")
    if r.status_code != 200:
        return ""
    it = r.json()
    parts = [f"# {it.get('title', '')}", f"(▲{it.get('points', 0)})", ""]
    if it.get("text"):
        parts.append(_strip_tags(it["text"]))

    def walk(node, depth=0):
        for ch in (node.get("children") or [])[:30]:
            txt = _strip_tags(ch.get("text") or "")
            if txt:
                parts.append("  " * depth + f"- {txt}")
            walk(ch, depth + 1)
    walk(it)
    return "\n".join(parts)[:max_chars]


def _strip_tags(html: str) -> str:
    html = (html.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&quot;", '"').replace("&#x27;", "'").replace("&#x2F;", "/"))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


# ── github (unauthenticated api) ──────────────────────────────────────────────
def _github_search(query: str, limit: int) -> List[dict]:
    r = _get("https://api.github.com/search/repositories",
             params={"q": query, "sort": "stars", "per_page": limit})
    if r.status_code != 200:
        return []
    out = []
    for repo in r.json().get("items", [])[:limit]:
        out.append({
            "title": repo.get("full_name", ""),
            "url": repo.get("html_url", ""),
            "source": "GitHub",
            "meta": f"★{repo.get('stargazers_count', 0)} · {repo.get('language') or '—'}",
            "snippet": repo.get("description", "") or "",
        })
    return out


def _github_read(url: str, max_chars: int) -> str:
    m = re.search(r"github\.com/([^/]+)/([^/#?]+)", url)
    if not m:
        return ""
    owner, repo = m.group(1), m.group(2).removesuffix(".git")
    info = _get(f"https://api.github.com/repos/{owner}/{repo}")
    parts: List[str] = []
    if info.status_code == 200:
        d = info.json()
        parts += [
            f"# {d.get('full_name', '')}",
            f"★{d.get('stargazers_count', 0)} · {d.get('language') or '—'} · "
            f"{d.get('open_issues_count', 0)} open issues",
            d.get("description", "") or "",
        ]
        if d.get("topics"):
            parts.append("topics: " + ", ".join(d["topics"]))
        parts.append("")
    # README — ask the api for the raw bytes (no base64 decode needed)
    readme = requests.get(
        f"https://api.github.com/repos/{owner}/{repo}/readme",
        headers={"User-Agent": _UA, "Accept": "application/vnd.github.raw"},
        timeout=15,
    )
    if readme.status_code == 200:
        parts.append("## README\n" + readme.text)
    return "\n".join(parts)[:max_chars] if parts else ""


# ── youtube (yt-dlp: metadata + transcript) ───────────────────────────────────
def _youtube_read(url: str, max_chars: int) -> str:
    try:
        meta = subprocess.run(
            ["yt-dlp", "-q", "--no-warnings", "--skip-download", "--dump-json", url],
            capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return "[error] yt-dlp not installed"
    except subprocess.TimeoutExpired:
        return "[error] yt-dlp timed out"
    parts: List[str] = []
    if meta.returncode == 0 and meta.stdout.strip():
        try:
            d = json.loads(meta.stdout)
            parts += [
                f"# {d.get('title', '')}",
                f"by {d.get('uploader', '')} · {d.get('view_count', 0):,} views · "
                f"{d.get('duration_string', '')}",
                "",
                (d.get("description", "") or "")[:1500],
            ]
        except Exception:
            pass
    transcript = _youtube_transcript(url)
    if transcript:
        parts.append("\n## Transcript\n" + transcript)
    return ("\n".join(parts)[:max_chars]
            or "[error] could not read video (private / no captions)")


def _youtube_transcript(url: str) -> str:
    import glob
    import os
    import tempfile
    d = tempfile.mkdtemp(prefix="yt_")
    out = os.path.join(d, "v")
    try:
        subprocess.run(
            ["yt-dlp", "-q", "--no-warnings", "--skip-download",
             "--write-auto-subs", "--write-subs", "--sub-lang", "en.*",
             "--sub-format", "vtt", "-o", out, url],
            capture_output=True, text=True, timeout=60)
    except Exception:
        return ""
    vtts = glob.glob(os.path.join(d, "*.vtt"))
    if not vtts:
        return ""
    raw = open(vtts[0], encoding="utf-8", errors="replace").read()
    lines, seen = [], set()
    for ln in raw.splitlines():
        ln = ln.strip()
        if (not ln or "-->" in ln or ln.startswith(("WEBVTT", "Kind:", "Language:"))
                or ln.isdigit()):
            continue
        ln = re.sub(r"<[^>]+>", "", ln)
        if ln and ln not in seen:           # auto-subs repeat lines heavily
            seen.add(ln)
            lines.append(ln)
    return " ".join(lines)


# ── rss / atom ────────────────────────────────────────────────────────────────
def _rss_read(url: str, limit: int) -> List[dict]:
    from utils.web_utils import _clean_xml
    r = _get(url, accept_json=False)
    if r.status_code != 200:
        return []
    blocks = re.findall(r"<(?:item|entry)\b.*?</(?:item|entry)>", r.text, re.DOTALL)
    out = []
    for block in blocks[:limit]:
        def grab(tag):
            mm = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", block, re.DOTALL)
            return _clean_xml(mm.group(1)) if mm else ""
        link = grab("link")
        if not link:
            lm = re.search(r'<link[^>]*href="([^"]+)"', block)
            link = lm.group(1) if lm else ""
        out.append({
            "title": grab("title"),
            "url": link,
            "date": grab("pubDate") or grab("updated"),
            "snippet": (grab("description") or grab("summary"))[:220],
        })
    return out


# ── public entrypoints ────────────────────────────────────────────────────────
def reach_search(query: str, platform: Optional[str] = None, limit: int = 5) -> str:
    """Search one platform (or the web). ``platform`` can also be given as a
    ``prefix:`` on the query ("reddit: rust async", "gh: voxel engine")."""
    query = (query or "").strip()
    if not query:
        return "[error] empty query"
    limit = max(1, min(int(limit or 5), 15))

    if not platform:
        m = re.match(r"\s*([A-Za-z]+)\s*:\s*(.+)", query)
        if m and m.group(1).lower() in _PREFIX:
            platform, query = _PREFIX[m.group(1).lower()], m.group(2).strip()
    platform = _PREFIX.get((platform or "web").lower(), "web")

    if platform == "web":
        from utils.web_utils import web_search
        return web_search(query, limit)

    try:
        items: List[dict] = []
        if platform == "reddit":
            items = _reddit_search(query, limit)
        elif platform == "hackernews":
            items = _hn_search(query, limit)
        elif platform == "github":
            items = _github_search(query, limit)
        elif platform == "rss":
            # an rss "query" is a feed url; no site-scoped fallback applies
            return _fmt_items(query, platform, _rss_read(query, limit))
        if items:
            return _fmt_items(query, platform, items)
    except Exception as e:
        logger.warning("reach_search[%s] failed: %s — falling back to web", platform, e)

    # backup chain (Agent-Reach's "primary + backup"): site-scoped web search.
    # youtube has no key-less search api, so it always lands here.
    site = _SITE.get(platform)
    try:
        from utils.web_utils import web_search
        q = f"site:{site} {query}" if site else query
        out = web_search(q, limit)
        return f"(via web · {platform} channel returned nothing)\n{out}" if site else out
    except Exception as e2:
        return f"[error] reach_search failed: {e2}"


def _fmt_compact(items: List[dict]) -> str:
    out = []
    for i, it in enumerate(items, 1):
        line = f"{i}. {(it.get('title') or '')[:90]}"
        meta = it.get("meta") or it.get("source") or ""
        if meta:
            line += f"  ({meta})"
        if it.get("url"):
            line += f"\n   {it['url']}"
        out.append(line)
    return "\n".join(out)


def reach_trending(topic: str = "", limit: int = 8) -> str:
    """What's buzzing on a topic across the reliable channels — Hacker News
    + Reddit + Google News — merged into one digest. (X/Twitter is omitted:
    no key-less API and its mirrors are unreliable.) With no topic, pulls
    the HN front page + general tech news."""
    topic = (topic or "").strip()
    half = max(2, limit // 2)
    blocks = []

    # Hacker News (topic search, or the front page when no topic)
    try:
        if topic:
            hn = _hn_search(topic, half)
        else:
            r = _get("https://hn.algolia.com/api/v1/search",
                     params={"tags": "front_page", "hitsPerPage": half})
            hn = []
            if r.status_code == 200:
                for h in r.json().get("hits", [])[:half]:
                    oid = h.get("objectID", "")
                    hn.append({
                        "title": h.get("title") or "",
                        "url": h.get("url") or f"https://news.ycombinator.com/item?id={oid}",
                        "meta": f"▲{h.get('points', 0)}"})
        if hn:
            blocks.append("**🔸 Hacker News**\n" + _fmt_compact(hn))
    except Exception as e:  # noqa: BLE001
        logger.debug("trending hn failed: %s", e)

    # Reddit (RSS search)
    try:
        rd = _reddit_search(topic or "technology", half)
        if rd:
            blocks.append("**🔸 Reddit**\n" + _fmt_compact(rd))
    except Exception as e:  # noqa: BLE001
        logger.debug("trending reddit failed: %s", e)

    # News headlines
    try:
        from utils.web_utils import _google_news_search
        nw = _google_news_search(topic or "technology trending", half)
        if nw:
            blocks.append("**🔸 News**\n" + _fmt_compact(nw))
    except Exception as e:  # noqa: BLE001
        logger.debug("trending news failed: %s", e)

    if not blocks:
        return f"🔥 reach_trending: nothing found for {topic!r}"
    head = f"🔥 Trending — {topic}" if topic else "🔥 Trending now"
    return head + "\n\n" + "\n\n".join(blocks)


def reach_read(url: str, max_chars: int = 8000) -> str:
    """Fetch the readable content of one item — auto-routing by URL host to
    the reddit thread / HN discussion / github repo / youtube transcript
    reader, falling back to a plain web_fetch for anything else (or if the
    structured channel comes back empty)."""
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "[error] reach_read needs a full http(s) URL"
    max_chars = max(500, min(int(max_chars or 8000), 40000))
    platform = _detect_platform(url)
    try:
        text = ""
        if platform == "reddit":
            text = _reddit_read(url, max_chars)
        elif platform == "hackernews":
            text = _hn_read(url, max_chars)
        elif platform == "github":
            text = _github_read(url, max_chars)
        elif platform == "youtube":
            text = _youtube_read(url, max_chars)
        if text and not text.startswith("[error]"):
            return f"[{platform}] {url}\n\n{text}"
    except Exception as e:
        logger.warning("reach_read[%s] failed: %s — falling back to web_fetch", platform, e)
    # fallback: generic readable fetch (the upstream's "primary + backup" idea)
    from utils.web_utils import web_fetch
    return web_fetch(url, summarize=False)
