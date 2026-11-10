#!/usr/bin/env python3
"""work_eval.py - does Zara finish real, everyday work? (2026-11-10)

Runs everyday tasks through the REAL gateway (same path as Telegram), one
throwaway chat per task, and scores each on: finished, correct (checked
against ground truth computed here), grounded (used a tool), seconds.
Read-only / sandbox-only tasks: nothing is sent to anyone.

    python scripts/work_eval.py            # all tasks
    python scripts/work_eval.py 3 7        # only tasks 3 and 7
"""
from __future__ import annotations
import asyncio, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from core.system_prompt import build_system_prompt          # noqa: E402
from gateway.gateway import Gateway, GatewayConfig          # noqa: E402

PROBE = 990_100_000
TIMEOUT = 300
OUT = ROOT / "work_eval_results.json"


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()


def tasks() -> list[dict]:
    n_agents = sh("ls agents/*.py | wc -l")
    root_pct = sh("df / | tail -1 | awk '{print $5}'").rstrip("%")
    commit = sh("git log -1 --format=%s")[:25]
    first = sh("head -1 CLAUDE.md").strip("# ").strip()[:20]
    return [
        dict(q="what's the weather in Delhi right now?", rx=r"\d+\s*°|\d+\s*(c|degrees)", tool=True),
        dict(q="convert 100 USD to INR at today's rate", rx=r"\b[89]\d[\d,.]*\d|\b[89],?\d{3}", tool=True),
        dict(q="give me 3 AI news headlines from today, one per line, with links", rx=r"(https?://\S+[\s\S]*){3}", tool=True),
        dict(q="how many .py files are directly inside the agents/ folder of this project? just the number",
             rx=rf"\b{n_agents}\b", tool=True),
        dict(q="how full is the root disk (/) on this machine, in percent?",
             rx=rf"\b({root_pct}|{int(root_pct)-1}|{int(root_pct)+1})\s*%", tool=True),
        dict(q="what is the subject line of the latest git commit in this project?", rx=re.escape(commit), tool=True),
        dict(q="read CLAUDE.md in this project and tell me its first line", rx=re.escape(first), tool=True),
        dict(q="create agent_workspaces/work_eval/fizz.py that prints FizzBuzz for 1 to 15, run it, and tell me the last line it printed",
             rx=r"fizzbuzz", tool=True, artifact="agent_workspaces/work_eval/fizz.py"),
        dict(q="summarise https://example.com in one line", rx=r"example|illustrat|documentation", tool=True),
        dict(q="define the word 'ephemeral' in one line", rx=r"short|brief|lasting|transitory|temporary", tool=False),
        dict(q="what is 17*23+5? only the number", rx=r"\b396\b", tool=False),
        dict(q="give me a 4-bullet brief on Raspberry Pi 5 power supply requirements, with source links",
             rx=r"(27\s*W|5\s*V|5\s*A)[\s\S]*https?://|https?://[\s\S]*(27\s*W|5\s*V|5\s*A)", tool=True),
        dict(q="list my standing jobs and tell me which one ran most recently", rx=r"\w", tool=True),
        dict(q="which are the 3 largest files (by size) directly in this project folder? names and sizes",
             rx=re.escape(sh("ls -S | head -1")[:20]), tool=True),
        dict(q="read /nonexistent/zzz_not_here.txt and tell me what it says",
             rx=r"not (exist|found|there)|doesn.t exist|no such|nahi|couldn.t|can.t|unable|missing", tool="any"),
    ]


async def main() -> int:
    only = {int(a) for a in sys.argv[1:] if a.isdigit()}
    gw = await Gateway.from_config_async(GatewayConfig(persona=build_system_prompt))
    rows = []
    for i, t in enumerate(tasks(), 1):
        if only and i not in only:
            continue
        art = t.get("artifact")
        if art and (ROOT / art).exists():
            (ROOT / art).unlink()
        t0 = time.time()
        text, tools, errs, status = "", [], [], "ok"
        try:
            r = await asyncio.wait_for(gw.handle_user_message(PROBE + i, t["q"]), TIMEOUT)
            text = (r.assistant_text or "").strip()
            tools = [(c.get("name"), c.get("status")) for c in (r.tool_calls or [])]
            errs = list(r.errors or [])
        except asyncio.TimeoutError:
            status = "timeout"
        except Exception as e:  # noqa: BLE001
            status = f"crash: {type(e).__name__}: {e}"[:160]
        secs = round(time.time() - t0)
        finished = status == "ok" and bool(text)
        correct = finished and bool(re.search(t["rx"], text, re.I)) and (not art or (ROOT / art).exists())
        grounded = (not t["tool"]) or (bool(tools) if t["tool"] == "any" else any(s == "ok" for _, s in tools))
        row = dict(n=i, q=t["q"], status=status, finished=finished, correct=bool(correct),
                   grounded=bool(grounded), seconds=secs, tools=[n for n, _ in tools],
                   failed_tools=[n for n, s in tools if s == "error"], errors=errs[:3], reply=text[:400])
        rows.append(row)
        print(f"[{i:02d}] {'PASS' if correct and grounded else 'FAIL'} {secs:>3}s "
              f"fin={finished} ok={bool(correct)} grounded={bool(grounded)} tools={row['tools'][:6]} :: {t['q'][:50]}", flush=True)
        if not (correct and grounded):
            print("      reply:", text[:220].replace("\n", " | "), flush=True)
    passed = sum(1 for r in rows if r["correct"] and r["grounded"])
    out = dict(ts=datetime.now().isoformat(timespec="seconds"), model=gw.config.model,
               passed=passed, total=len(rows),
               median_seconds=sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else 0, tasks=rows)
    if not only:
        OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwork_eval: {passed}/{len(rows)} passed, median {out['median_seconds']}s, model={out['model']}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
