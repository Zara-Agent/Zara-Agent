"""
health_tools — Zara self-diagnostics + boot-time secrets check.

`zara_healthcheck` (gateway skill) reports a live status line: which model is
serving turns (named, plus a real probe), Ollama/NIM reachability, token
presence + validity (Notion, GitHub), memory store, and disk. Also exposes
`missing_secrets()` so the bot can warn at startup BEFORE a tool fails
silently (which is exactly what made "notion doesn't work" hard to diagnose).

The model line was added 2026-08-30. Until then this docstring and the skill
description both claimed to report "Ollama/model" while `_ollama()` only
counted tags — so "which model are you running on" had no grounded answer
anywhere in the process and Zara filled the gap by guessing.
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


def _model() -> str:
    """Name the model serving THIS chat, then prove it answered.

    `_ollama()` only shows the endpoint is alive and how many tags exist — it
    never names the model, so there was no tool-backed answer to "what model
    are you on" and Zara filled the gap by guessing.

    Reports exactly ONE name. An earlier version of this function also printed
    other models' names on a "per-turn overrides" line. That was a mistake, and a measured
    one: asked "you're on gemma4:31b-cloud right?" she read gemma4 off that
    line and agreed with the false premise — the exact fabrication this
    function exists to prevent. A distractor name is never printed unless it
    is actually serving.
    """
    try:
        from core.config import MODEL, MODEL_FROM_ENV
    except Exception as e:  # noqa: BLE001
        return f"⚠️ Model: config unreadable ({type(e).__name__})"

    serving = MODEL
    fb = os.environ.get("OLLAMA_FALLBACK_MODEL", "qwen3:0.6b")
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
    # The shim picks its primary backend from the model NAME, not the URL
    # (nim_shim.is_nim_model: namespaced vendor/model => NIM, bare tag =>
    # Ollama). Labelling by URL alone reported an Ollama tag as "NVIDIA NIM".
    if ":11435" in url:
        via = ("NVIDIA NIM" if "/" in serving else "Ollama")
        via = f"{via}, through the local shim"
    else:
        via = "Ollama"
    out = [f"Model serving this chat: {serving} (backend: {via})",
           "That is the ONLY correct answer to 'which model are you on'. If "
           "Owner names a different model, he is mistaken — correct him with "
           "the name above rather than agreeing with him."]
    if not MODEL_FROM_ENV:
        out.append("⚠️ OLLAMA_MODEL is UNSET — that name is config.py's "
                   "default, not a deliberate choice. Say so if asked.")
    try:
        r = requests.post(url, timeout=15, json={
            "model": serving, "stream": False,
            "messages": [{"role": "user", "content": "ping"}],
            "options": {"num_predict": 1},
        })
        if r.status_code != 200:
            out.append(f"❌ probe HTTP {r.status_code} — {serving} is NOT "
                       f"answering, so turns are degrading to {fb}")
        else:
            try:
                served = ((r.json() or {}).get("model") or "").strip()
            except Exception:  # noqa: BLE001
                served = ""
            if served and served != serving:
                out.append(f"⚠️ probe was answered by {served}, NOT {serving} "
                           f"— failover is active; the honest answer is "
                           f"{served}")
            else:
                out.append("✅ answered a live probe just now")
    except Exception as e:  # noqa: BLE001
        out.append(f"❌ probe failed ({type(e).__name__}) — {serving} is not "
                   f"reachable, so turns are degrading to {fb}")
    return "\n  ".join(out)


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
    lines += [f"  {_model()}", f"  {_ollama()}", f"  {_notion()}",
              f"  {_github()}", f"  {_memory()}", f"  {_disk()}"]
    miss = [label for env, label, _ in _SECRETS if not os.environ.get(env)]
    if miss:
        lines.append(f"  ⚠️ unset secrets: {', '.join(miss)}")
    return "\n".join(lines)


async def zara_healthcheck_fn(args, *, ctx):
    return await asyncio.to_thread(_healthcheck)
