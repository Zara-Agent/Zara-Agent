"""
health_tools — Zara self-diagnostics + boot-time secrets check.

`zara_healthcheck` (gateway skill) reports a live status line: Ollama/model,
token presence + validity (Notion, GitHub), memory store, and disk. Also
exposes `missing_secrets()` so the bot can warn at startup BEFORE a tool fails
silently (which is exactly what made "notion doesn't work" hard to diagnose).
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil

import requests

logger = logging.getLogger(__name__)

# (env var, human label, critical?)
_SECRETS = [
    ("NOTION_TOKEN", "Notion", False),
    ("GITHUB_MEMORY_TOKEN", "GitHub", False),
    ("DISCORD_TOKEN_ZARA", "Discord (Zara)", True),
]


def missing_secrets() -> list[str]:
    """Critical secrets that are unset — for a boot-time warning."""
    return [label for env, label, crit in _SECRETS if crit and not os.environ.get(env)]


def _ollama() -> str:
    try:
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
        base = url.split("/api/")[0]
        r = requests.get(f"{base}/api/tags", timeout=4)
        if r.status_code == 200:
            n = len(r.json().get("models", []))
            return f"✅ Ollama up ({n} models)"
        return f"⚠️ Ollama HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"❌ Ollama unreachable ({type(e).__name__})"


def _notion() -> str:
    tok = os.environ.get("NOTION_TOKEN", "")
    if not tok:
        return "❌ Notion — NOTION_TOKEN not set"
    try:
        r = requests.get("https://api.notion.com/v1/users/me",
                         headers={"Authorization": f"Bearer {tok}",
                                  "Notion-Version": "2022-06-28"}, timeout=10)
        return "✅ Notion token valid" if r.status_code == 200 else f"❌ Notion HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"⚠️ Notion check failed ({type(e).__name__})"


def _github() -> str:
    tok = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
           or os.environ.get("GITHUB_MEMORY_TOKEN") or "")
    if not tok:
        return "❌ GitHub — no token set"
    try:
        r = requests.get("https://api.github.com/user",
                         headers={"Authorization": f"token {tok}", "User-Agent": "zara"},
                         timeout=12)
        if r.status_code != 200:
            return f"❌ GitHub HTTP {r.status_code}"
        scopes = r.headers.get("x-oauth-scopes", "")
        can_repo = "repo" in scopes
        return (f"✅ GitHub as {r.json().get('login')} "
                f"({'can create repos' if can_repo else 'NO repo scope'})")
    except Exception as e:  # noqa: BLE001
        return f"⚠️ GitHub check failed ({type(e).__name__})"


def _disk() -> str:
    try:
        u = shutil.disk_usage(os.path.expanduser("~"))
        free = u.free / (1024 ** 3)
        return f"{'✅' if free > 1 else '⚠️'} Disk free: {free:.1f} GB"
    except Exception:
        return "disk: ?"


def _memory() -> str:
    d = os.environ.get("AGENT_MEMORY_DIR", os.path.expanduser("~/zara_memory"))
    return f"✅ Memory dir: {d}" if os.path.isdir(d) else f"❌ Memory dir missing: {d}"


def _healthcheck() -> str:
    lines = ["🩺 Zara health:"]
    lines += [f"  {_ollama()}", f"  {_notion()}", f"  {_github()}",
              f"  {_memory()}", f"  {_disk()}"]
    miss = [label for env, label, _ in _SECRETS if not os.environ.get(env)]
    if miss:
        lines.append(f"  ⚠️ unset secrets: {', '.join(miss)}")
    return "\n".join(lines)


async def zara_healthcheck_fn(args, *, ctx):
    return await asyncio.to_thread(_healthcheck)
