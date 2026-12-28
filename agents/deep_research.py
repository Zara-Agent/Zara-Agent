"""
deep_research — native, iterative multi-source research (Perplexity-style).

NOT the Perplexity paid API (paid APIs are a hard no). This is the same
*shape* as Perplexity Deep Research, built native on Zara's own web tools:

    plan  → search → fetch → REFLECT on gaps → follow-up search/fetch
          → synthesise a CITED markdown report

The difference from the old single-pass researcher: multiple sub-queries
across several angles, a second reflective round that targets what's still
missing, more sources read, and a citation-grounded synthesis.

Pure logic — the caller injects the LLM (``llm_async``) and an optional
``progress`` callback (None = run quietly, e.g. scheduled briefings), so
the engine is shared by Zoya (researcher) and Nova (ml_intern) without
either depending on the other.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Awaitable, Callable, Optional

from utils.web_utils import web_fetch, web_search  # patched in tests

logger = logging.getLogger(__name__)


async def _in_executor(fn, *args):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, fn, *args)


def _parse_query_list(raw: str, fallback: list[str]) -> list[str]:
    raw = re.sub(r"```json|```", "", raw or "").strip()
    try:
        qs = json.loads(raw)
        if isinstance(qs, list) and qs:
            out = [str(q).strip() for q in qs if str(q).strip()]
            if out:
                return out
    except Exception:
        pass
    # last-ditch: pull quoted strings or lines
    lines = [ln.strip("-• \t") for ln in raw.splitlines() if ln.strip()]
    return [ln for ln in lines if ln][:3] or fallback


async def deep_research(
    topic: str,
    llm_async: Callable[..., Awaitable[str]],
    *,
    rounds: int = 2,
    queries_per_round: int = 3,
    results_per_query: int = 4,
    max_fetch: int = 8,
    progress: Optional[Callable[[str], Awaitable[None]]] = None,
    synth_system: Optional[str] = None,
    ctx: int = 16384,
) -> tuple[str, list[str]]:
    """Run iterative deep research on ``topic``; return (report_md, sources).

    ``llm_async(messages, temperature=, ctx=)`` -> str is the model call.
    ``progress(msg)`` (optional, async) streams short status lines.
    """
    topic = (topic or "").strip()
    today = datetime.now().strftime("%A, %d %B %Y")
    year = datetime.now().year
    # Is THIS topic time-sensitive? Only news-y topics should bias the
    # planner's queries toward recency — forcing "latest/2026" onto a
    # definitional topic ("how does RAG work") routes it to Google News
    # instead of the authoritative Wikipedia grounding it wants.
    _news_kw = ("news", "latest", "today", "this week", "breaking", "update",
                "recent", "happening", "headlines", "announced", "release",
                str(year), str(year - 1))
    news_intent = any(k in topic.lower() for k in _news_kw)

    async def say(msg: str) -> None:
        if progress is not None:
            try:
                await progress(msg)
            except Exception:
                logger.debug("deep_research: progress callback failed", exc_info=True)

    async def plan(round_no: int, found: str) -> list[str]:
        recency = (
            f" The user wants CURRENT information, so bias queries toward "
            f"recency — include '{year}', 'latest', or 'this week' where it "
            f"makes sense." if news_intent else "")
        if round_no == 0:
            sys = (
                f"You are a research planner. Today is {today}. Generate "
                "distinct, specific web search queries that together cover the "
                "topic from several angles (key concepts, developments, data, "
                f"context, criticism).{recency} "
                "Return a JSON list of strings only, no extra text.")
            user = f"Topic: {topic}\nNumber of queries: {queries_per_round}"
        else:
            sys = (
                f"You are a research planner running a FOLLOW-UP round. Today "
                f"is {today}. Given the topic and what has been found so far, "
                "identify the GAPS and generate NEW, more specific queries to "
                f"fill them (avoid repeating earlier angles).{recency} "
                "Return a JSON list of strings only.")
            user = (f"Topic: {topic}\nNumber of new queries: {queries_per_round}"
                    f"\n\nFound so far:\n{found[:6000]}")
        raw = await llm_async(
            [{"role": "system", "content": sys},
             {"role": "user", "content": user}],
            temperature=0.3)
        if news_intent:
            fallback = [f"{topic} {year}", f"{topic} latest news", f"{topic} this week"]
        else:
            fallback = [topic, f"{topic} explained", f"{topic} overview"]
        return _parse_query_list(raw, fallback)[:queries_per_round]

    seen_urls: list[str] = []
    snippets: list[str] = []
    asked: set[str] = set()

    for rnd in range(max(1, rounds)):
        queries = await plan(rnd, "\n".join(snippets))
        if not queries:
            break
        for q in queries:
            ql = q.lower()
            if ql in asked:
                continue
            asked.add(ql)
            await say(f"🔎 {q}")
            res = await _in_executor(web_search, q, results_per_query)
            if res:
                snippets.append(f"### query: {q}\n{res}")
                for url in re.findall(r"https?://[^\s\)\]]+", res):
                    u = url.strip().rstrip(".,)”")
                    if u not in seen_urls:
                        seen_urls.append(u)
            await asyncio.sleep(0.3)

    # Read a few of the most promising pages for extra depth. RAW fetch
    # (no per-page LLM) for speed; skip URLs that won't yield article text:
    #   • news.google.com / rss redirects (400 on direct fetch);
    #   • bare-domain HOMEPAGES (Google News reports the publisher's home
    #     URL, e.g. https://www.reuters.com, not the article — fetching it
    #     just pulls nav/paywall junk into the synthesis). News synthesis
    #     already rides the rich RSS snippets; real article/Wikipedia URLs
    #     (with a path) still get fetched for depth.
    def _is_homepage(u: str) -> bool:
        m = re.match(r"https?://[^/]+(/?)$", u.strip())
        return m is not None
    pages: list[str] = []
    fetched = 0
    for url in seen_urls:
        if fetched >= max_fetch:
            break
        if "news.google.com" in url or "/rss/" in url or _is_homepage(url):
            continue
        try:
            page = await _in_executor(web_fetch, url, f"Research about {topic}", False)
        except Exception:
            page = ""
        if page and "❌" not in page[:40]:
            pages.append(f"SOURCE: {url}\n{page[:3000]}")
            fetched += 1
        await asyncio.sleep(0.2)

    # The search snippets (headlines, dates, sources) are ALWAYS included —
    # for news especially they're the richest, most reliable signal; the
    # fetched page bodies are a bonus on top.
    blocks = list(snippets)
    if pages:
        blocks.append("\n\n".join(pages))
    sources_block = "\n\n".join(blocks)
    if not sources_block.strip():
        # Also an [error], for the same reason as the empty synthesis below:
        # a report with no sources in it is a failed run, and callers must be
        # able to tell. Returning markdown here made it look like research.
        logger.warning("deep_research: no usable sources (topic %d chars)", len(topic))
        return (f"[error] deep research found no usable web sources for "
                f"{topic!r} (search and fetch both returned nothing).", [])

    # Window honesty (2026-08-31): a "last ~12 hours" topic must not be
    # satisfied by 4-day-old items framed as current. When the topic carries
    # an explicit time window, synthesis must date-check every finding
    # against it -- or say plainly that nothing fresh exists.
    _win = re.search(r"last\s+~?(\d+)\s*(hour|hr|h|minute|min|day|wk|week)s?\b",
                     topic.lower())
    if _win:
        _n, _u = _win.group(1), _win.group(2)
        window_rule = (
            f"\n\nWINDOW: the user asked for news from the last ~{_n} {_u}s "
            f"(as of {today}). Every finding you keep must carry a date "
            "INSIDE that window. If an item is dated outside it, either drop "
            "it or label it clearly '(dated X \u2014 outside the requested "
            "window)'. If NO source falls inside the window, OPEN the report "
            "with exactly that \u2014 'nothing fresh in the requested window' "
            "\u2014 and keep it short. Stale items silently framed as current "
            "are a worse failure than an honest empty report.")
    else:
        window_rule = ""
    await say("✍️ synthesising the report")
    synth_sys = (synth_system or (
        "You are an elite research analyst. Write a thorough, objective, "
        "well-structured, citation-grounded Markdown report.")) + (
        f"\n\nCRITICAL — TODAY IS {today}. Report only information that is "
        f"current as of today. The SOURCES below are fresh web results; rely "
        f"ONLY on them and treat the dates they state as authoritative. Do NOT "
        f"fall back on your own prior knowledge or training data — if it isn't "
        f"in the sources, leave it out. Never present {year-1} or {year-2} "
        f"information as if it were the latest; if the freshest source is old, "
        f"say so explicitly rather than guessing.") + window_rule
    report = await llm_async(
        [{"role": "system", "content": synth_sys},
         {"role": "user", "content": (
             f"Write a comprehensive, CITED Markdown research report on: "
             f"**{topic}**.\n\nToday is {today}. Base it ONLY on these "
             f"collected sources — cite them inline as [1], [2], … keyed to the "
             f"## Sources list. Do NOT invent facts that aren't in the sources, "
             f"and do NOT use training-data knowledge.\n\nSOURCES:\n"
             f"{sources_block[:14000]}\n\nStructure:\n"
             "# [Title]\n## Executive Summary\n## Key Findings (bulleted, each "
             "ending with its [n] citation)\n## Detailed Analysis\n"
             "## Trends & Outlook\n## Sources (numbered list of the URLs)\n\n"
             "Be specific and factual. Output ONLY the markdown report.")}],
        temperature=0.4, ctx=ctx)
    if not report:
        # An empty synthesis is a FAILURE, not a report with a sad note in it.
        # The old placeholder read as a successful result to every caller, so
        # a dead run was archived and delivered as though it had worked.
        logger.warning("deep_research: synthesis returned empty (topic %d chars)", len(topic))
        return (f"[error] research synthesis failed for {topic!r} — the model "
                f"returned nothing. {len(seen_urls)} source(s) were collected."),\
               seen_urls[:max_fetch]
    return report, seen_urls[:max_fetch]
