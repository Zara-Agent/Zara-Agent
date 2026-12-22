"""
notion_tools — Notion integration for the v2 gateway.

The legacy v1 agent had Notion (search/read/create/append) but it lived
in `core/android_agent.py` and was never exposed to the v2 gateway — so once
the gateway became primary, Zara lost Notion. This module re-implements
the four operations cleanly and registers them as gateway skills.

Auth: NOTION_TOKEN from core.config (integration token). All calls are
run in a thread so they don't block the async event loop.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import requests

from core.config import NOTION_TOKEN, NOTION_VERSION, NOTION_BASE

logger = logging.getLogger(__name__)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def _clean_id(raw: str) -> str:
    """Normalise a Notion page/db id or URL into a dashed uuid."""
    raw = (raw or "").strip().rstrip("/")
    if "notion.so/" in raw:
        raw = raw.split("notion.so/")[-1].split("?")[0].split("#")[0]
        if "-" in raw:
            raw = raw.split("-")[-1]
    raw = re.sub(r"[^a-f0-9]", "", raw.lower())
    if len(raw) == 32:
        raw = f"{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:]}"
    return raw


def _title_of(obj: dict) -> str:
    """Best-effort page/db title."""
    props = obj.get("properties", {})
    for v in props.values():
        if v.get("type") == "title":
            parts = v.get("title", [])
            return "".join(p.get("plain_text", "") for p in parts) or "(untitled)"
    # databases have a top-level title array
    if obj.get("title"):
        return "".join(p.get("plain_text", "") for p in obj["title"]) or "(untitled)"
    return "(untitled)"


def _blocks_to_text(blocks: list) -> str:
    out = []
    for b in blocks:
        t = b.get("type")
        data = b.get(t, {})
        rich = data.get("rich_text", []) if isinstance(data, dict) else []
        line = "".join(r.get("plain_text", "") for r in rich)
        if line:
            out.append(line)
    return "\n".join(out)


# ── operations (sync; wrapped in to_thread by the skills) ──────────────────────

def _search(query: str, limit: int = 10) -> str:
    if not NOTION_TOKEN:
        return "[error] Notion is not configured (NOTION_TOKEN missing)."
    r = requests.post(
        f"{NOTION_BASE}/search",
        headers=_headers(),
        json={"query": query, "page_size": limit},
        timeout=15,
    )
    if r.status_code != 200:
        return f"[error] Notion search failed ({r.status_code}): {r.text[:200]}"
    results = r.json().get("results", [])
    if not results:
        return f"No Notion pages/databases matched {query!r}."
    lines = []
    for o in results[:limit]:
        kind = o.get("object", "?")
        lines.append(f"- [{kind}] {_title_of(o)} — id: {o.get('id')}")
    return "\n".join(lines)


def _read(page_id: str) -> str:
    if not NOTION_TOKEN:
        return "[error] Notion is not configured (NOTION_TOKEN missing)."
    pid = _clean_id(page_id)
    pr = requests.get(f"{NOTION_BASE}/pages/{pid}", headers=_headers(), timeout=15)
    if pr.status_code != 200:
        return f"[error] couldn't read page ({pr.status_code}): {pr.text[:200]}"
    title = _title_of(pr.json())
    br = requests.get(
        f"{NOTION_BASE}/blocks/{pid}/children?page_size=100",
        headers=_headers(), timeout=15,
    )
    body = _blocks_to_text(br.json().get("results", [])) if br.status_code == 200 else ""
    return f"# {title}\n\n{body}".strip()


def _para_blocks(text: str) -> list:
    """Turn plain text (newline-separated) into Notion paragraph blocks."""
    blocks = []
    for line in text.split("\n"):
        blocks.append({
            "object": "block",
            "type": "paragraph",
            "paragraph": {"rich_text": [{"type": "text", "text": {"content": line[:1900]}}]},
        })
    return blocks


def _create(parent_id: str, title: str, content: str = "") -> str:
    if not NOTION_TOKEN:
        return "[error] Notion is not configured (NOTION_TOKEN missing)."
    parent = _clean_id(parent_id)
    body = {
        "parent": {"page_id": parent},
        "properties": {
            "title": {"title": [{"type": "text", "text": {"content": title[:200]}}]}
        },
    }
    if content:
        body["children"] = _para_blocks(content)
    r = requests.post(f"{NOTION_BASE}/pages", headers=_headers(), json=body, timeout=15)
    if r.status_code not in (200, 201):
        return f"[error] create failed ({r.status_code}): {r.text[:200]}"
    return f"created page {title!r} (id: {r.json().get('id')})"


def _append(page_id: str, content: str) -> str:
    if not NOTION_TOKEN:
        return "[error] Notion is not configured (NOTION_TOKEN missing)."
    pid = _clean_id(page_id)
    r = requests.patch(
        f"{NOTION_BASE}/blocks/{pid}/children",
        headers=_headers(), json={"children": _para_blocks(content)}, timeout=15,
    )
    if r.status_code != 200:
        return f"[error] append failed ({r.status_code}): {r.text[:200]}"
    return f"appended to page {page_id}"


# ── gateway skill fns (async, non-blocking) ────────────────────────────────────

async def notion_search_fn(args, *, ctx):
    q = (args.get("query") or "").strip()
    if not q:
        return "[error] query is required"
    return await asyncio.to_thread(_search, q, int(args.get("limit", 10)))


async def notion_read_fn(args, *, ctx):
    pid = (args.get("page_id") or "").strip()
    if not pid:
        return "[error] page_id is required (id or notion.so URL)"
    return await asyncio.to_thread(_read, pid)


async def notion_create_fn(args, *, ctx):
    parent = (args.get("parent_id") or "").strip()
    title = (args.get("title") or "").strip()
    if not parent or not title:
        return "[error] parent_id and title are required"
    return await asyncio.to_thread(_create, parent, title, args.get("content", ""))


async def notion_append_fn(args, *, ctx):
    pid = (args.get("page_id") or "").strip()
    content = (args.get("content") or "").strip()
    if not pid or not content:
        return "[error] page_id and content are required"
    return await asyncio.to_thread(_append, pid, content)


# ── save / clip: turn web/research content into a Notion page ──────────────

def _resolve_parent_id(explicit: str = "") -> tuple[str | None, str | None]:
    """Pick where to save: explicit id > NOTION_INBOX_PAGE_ID env > a page
    titled 'Inbox' the integration can see > error."""
    import os
    if explicit:
        return _clean_id(explicit), None
    env = (os.environ.get("NOTION_INBOX_PAGE_ID") or "").strip()
    if env:
        return _clean_id(env), None
    try:
        r = requests.post(f"{NOTION_BASE}/search", headers=_headers(),
                          json={"query": "Inbox", "page_size": 5}, timeout=20)
        for x in r.json().get("results", []):
            if x.get("object") == "page":
                return x["id"], None
    except Exception:  # noqa: BLE001
        pass
    return None, ("no parent_id given and no NOTION_INBOX_PAGE_ID set (and no "
                  "'Inbox' page found). Pass parent_id — use notion_search to find one.")


async def notion_save_fn(args, *, ctx):
    """Save arbitrary content (web clip, research summary, idea) as a new
    Notion page. Composes nicely with reach_read / web_fetch."""
    title = (args.get("title") or "").strip()
    content = (args.get("content") or "").strip()
    if not title:
        return "[error] title is required"
    parent, err = await asyncio.to_thread(_resolve_parent_id, (args.get("parent_id") or "").strip())
    if err:
        return f"[error] {err}"
    return await asyncio.to_thread(_create, parent, title, content)
