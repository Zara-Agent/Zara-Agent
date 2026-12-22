#!/usr/bin/env python3
"""Count Zara's skills by building the real tool registry, offline.

    python scripts/count_skills.py            # print totals
    python scripts/count_skills.py --write    # regenerate docs/SKILLS.md
    python scripts/count_skills.py --check    # fail if docs/SKILLS.md is stale

What is counted:
  * tools: every distinct name registered in the Telegram gateway the way
    main_v2.py builds it, plus names that only the Discord bot registers.
  * SKILL.md workflows: the instruction packets in agent_skills/, listed apart.
What is not counted: skills you or the agent create at run time, tools from
external MCP servers, free-API specs added by the scout, and the private tool
lists inside sub-agents.

No credentials or network are used. The registry is built in a child process
with an empty environment and an empty data directory, so local state cannot
change the result. It needs the packages in requirements-ci.txt; a module that
fails to register is an error, never a silently smaller number.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "SKILLS.md"


def _one_line(text: str) -> str:
    """First sentence of a tool description, safe for a Markdown table."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)[0]
    if len(text) > 160:
        text = text[:157].rsplit(" ", 1)[0] + "..."
    return text.replace("|", "\\|")


def _block_network() -> None:
    import socket

    real_connect = socket.socket.connect

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise OSError("count_skills runs offline")
        return real_connect(sock, address)

    def getaddrinfo(*_a, **_k):
        raise OSError("count_skills runs offline")

    socket.socket.connect = connect
    socket.getaddrinfo = getaddrinfo


class _Problems(logging.Handler):
    """Collect the 'this part did not register' log lines."""

    PATTERN = re.compile(
        r"could not wrap|import failed|agent_skills|skills unavailable|"
        r"self_fix unavailable|telegram_tools:|tool_engine:|failed to register|"
        r"register\w* failed|register_\w+ failed", re.I)

    def __init__(self):
        super().__init__(logging.WARNING)
        self.found: list[str] = []

    def emit(self, record):
        message = record.getMessage()
        if self.PATTERN.search(message):
            self.found.append(message)


async def _collect() -> list[dict]:
    from unittest.mock import MagicMock

    problems = _Problems()
    logging.getLogger().addHandler(problems)

    import main_v2
    import core.android_agent as agent_mod
    from gateway.skill import Skill
    from tools.telegram_tools import register_telegram_tools
    from tools.tool_engine import register_tool_engine

    # Same steps, same order as main_v2.main().
    client = MagicMock()
    register_telegram_tools(client, agent_mod._TG_REGISTRY)
    register_tool_engine(client, agent_mod._TG_REGISTRY,
                         ollama_url=main_v2.OLLAMA_GENERATE_URL,
                         model=main_v2.MODEL)
    gw = (await main_v2._build_gateway(client))[0]
    main_v2._register_tg_registry_as_skills(gw)

    from gateway.self_fix import register_self_fix
    register_self_fix(gw.registry, gw)

    # Browser tools only register when a browser is installed. They ship with
    # the repo, so count them whatever this machine has.
    import tools.browser_tools as browser_tools
    browser_tools.available = lambda: True
    for skill in browser_tools.build_skills(Skill):
        gw.registry.add(skill)

    import code_graph
    code_graph.register(gw)

    # The Discord bot builds its own gateway; keep only what it adds.
    import discord_bot
    discord_gw = await discord_bot._build_gateway()

    if problems.found:
        raise RuntimeError("registration problems:\n  " + "\n  ".join(problems.found))

    main_names = {s.name for s in gw.registry.all()}
    rows = [(s, "Telegram") for s in gw.registry.all()]
    rows += [(s, "Discord only") for s in discord_gw.registry.all()
             if s.name not in main_names]
    return [{"name": s.name,
             "description": _one_line(s.description.split(" — agent skill:")[0]),
             "category": s.category or "general", "surface": surface,
             # a loaded SKILL.md packet, as opposed to a tool backed by code
             "workflow": "skill-md" in (s.tags or [])}
            for s, surface in rows]


def collect() -> list[dict]:
    """Build the registry in a clean child process and return one row per skill."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "skills.json"
        for name in ("data", "memory", ".agent_data"):
            (Path(tmp) / name).mkdir()
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "LANG": "C.UTF-8",
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT)] + [p for p in sys.path if p.endswith("site-packages")]),
            "AGENT_DATA_DIR": str(Path(tmp) / "data"),
            "AGENT_MEMORY_DIR": str(Path(tmp) / "memory"),
            "AGENT_SKILLS_DIR": str(ROOT / "agent_skills"),
            "ZARA_SEMANTIC_MEMORY": "0",
            "ZARA_DISABLE_AGENT_PUSH": "1",
        }
        # setup-python's interpreter on GitHub needs this to find libpython
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", str(out)],
            cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit("count_skills: could not build the registry")
        return json.loads(out.read_text(encoding="utf-8"))


def totals(rows: list[dict]) -> dict:
    tools = [r for r in rows if not r["workflow"]]
    return {
        "tools": len(tools),
        "telegram": sum(r["surface"] == "Telegram" for r in tools),
        "discord_only": sum(r["surface"] == "Discord only" for r in tools),
        "workflows": len(rows) - len(tools),
        "categories": dict(sorted(Counter(r["category"] for r in tools).items())),
    }


def render(rows: list[dict]) -> str:
    t = totals(rows)
    out = [
        "# Skills",
        "",
        "Generated by `python scripts/count_skills.py --write`. Do not edit by hand.",
        "",
        f"**{t['tools']} tools** ({t['telegram']} in the Telegram gateway, "
        f"{t['discord_only']} more only on Discord) and "
        f"**{t['workflows']} SKILL.md workflows**.",
        "",
        "Not counted: skills created at run time, external MCP server tools, "
        "and sub-agents' private tool lists.",
        "",
        "| Category | Tools |",
        "|---|---|",
    ]
    out += [f"| {name} | {n} |" for name, n in t["categories"].items()]

    def table(title: str, items: list[dict]):
        out.extend(["", f"## {title}", "", "| Name | Description |", "|---|---|"])
        out.extend(f"| `{r['name']}` | {r['description']} |"
                   for r in sorted(items, key=lambda r: r["name"]))

    for category in t["categories"]:
        table(category, [r for r in rows
                         if r["category"] == category and not r["workflow"]])
    table("SKILL.md workflows", [r for r in rows if r["workflow"]])
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["--child"]:
        _block_network()
        rows = asyncio.run(_collect())
        Path(argv[1]).write_text(json.dumps(rows), encoding="utf-8")
        sys.stdout.flush()
        os._exit(0)  # do not wait on threads the imports may have started
    rows = collect()
    t = totals(rows)
    print(f"tools: {t['tools']} (telegram {t['telegram']}, "
          f"discord only {t['discord_only']})")
    print(f"SKILL.md workflows: {t['workflows']}")
    for name, n in t["categories"].items():
        print(f"  {name}: {n}")
    if "--write" in argv:
        DOC.write_text(render(rows), encoding="utf-8")
        print(f"wrote {DOC.relative_to(ROOT)}")
    if "--check" in argv:
        current = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
        if current != render(rows):
            print("docs/SKILLS.md is out of date: run "
                  "python scripts/count_skills.py --write", file=sys.stderr)
            return 1
        stated = f"{t['tools']} tools and {t['workflows']} SKILL.md workflows"
        if stated not in (ROOT / "README.md").read_text(encoding="utf-8"):
            print(f"README.md should say: {stated}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
