"""
team_tools — a shared task board for Zara's multi-agent team.

One markdown board (TEAM_BOARD.md) that every agent can post status to and
anyone can read, so Owner (and the agents themselves) can see what Rhea / Sia /
Zoya / Nova / Myra are doing. Append-only log, newest last; `team_board` shows
the most recent entries.
"""
from __future__ import annotations

import asyncio
import os
from datetime import datetime

_STATUS_ICON = {"started": "🟡", "working": "🔧", "done": "✅",
                "blocked": "⛔", "handoff": "🤝", "note": "📝"}


def _board_path() -> str:
    root = os.path.expanduser(os.environ.get(
        "AGENT_WORKSPACE_ROOT", "~/files/agent_workspaces"))
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "TEAM_BOARD.md")


def _post(agent: str, status: str, detail: str) -> str:
    icon = _STATUS_ICON.get(status.lower(), "•")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"- [{ts}] {icon} **{agent}** · {status} · {detail}\n"
    p = _board_path()
    new = not os.path.exists(p)
    with open(p, "a", encoding="utf-8") as f:
        if new:
            f.write("# Zara team board\n\n")
        f.write(line)
    return f"posted to team board: {agent} · {status}"


def _read(limit: int = 20) -> str:
    p = _board_path()
    if not os.path.exists(p):
        return "team board is empty."
    lines = [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("- [")]
    if not lines:
        return "team board is empty."
    recent = lines[-int(limit):]
    return "📋 Team board (recent):\n" + "\n".join(recent)


async def team_post_fn(args, *, ctx):
    agent = (args.get("agent") or "").strip()
    status = (args.get("status") or "note").strip()
    detail = (args.get("detail") or "").strip()
    if not agent or not detail:
        return "[error] agent and detail are required"
    return await asyncio.to_thread(_post, agent, status, detail)


async def team_board_fn(args, *, ctx):
    return await asyncio.to_thread(_read, int(args.get("limit", 20)))
