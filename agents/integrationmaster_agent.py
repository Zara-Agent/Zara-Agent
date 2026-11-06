"""Integration status sub-agent (rebuilt 2026-11-06).

The previous version returned the same hard-coded 'roadmap' text for every
task. This one only reports what it actually checked on this machine."""
import asyncio
import logging
import os
import shutil
import subprocess
from typing import Dict, Optional

from agents.subagent_base import BaseSubAgent, SubAgentResult, register

logger = logging.getLogger(__name__)
REPO = "/opt/zara"


def _run(argv, timeout=20):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def _checks() -> list:
    rows = []
    # GitHub
    code, out = _run(["git", "-C", REPO, "remote", "get-url", "origin"])
    rows.append(("GitHub remote", code == 0, out[:120]))
    code, out = _run(["git", "-C", REPO, "ls-remote", "--heads", "origin"], timeout=30)
    rows.append(("GitHub reachable (git ls-remote)", code == 0,
                 f"{len(out.splitlines())} branches" if code == 0 else out[:160]))
    gh = shutil.which("gh")
    rows.append(("gh CLI installed", bool(gh), gh or "not installed"))
    rows.append(("GITHUB_TOKEN set", bool(os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")), "env"))
    # WhatsApp
    wa = shutil.which("whatsapp") or shutil.which("whatsapp-cli")
    rows.append(("WhatsApp CLI installed", bool(wa), wa or "not installed"))
    keys = [k for k in os.environ if k.startswith(("WHATSAPP", "WA_"))]
    rows.append(("WhatsApp API env vars", bool(keys), ", ".join(sorted(keys)) or "none"))
    return rows


class IntegrationmasterAgent(BaseSubAgent):
    name = "integrationmaster"
    description = ("Checks the REAL status of Zara's GitHub and WhatsApp integrations on "
                   "this machine (installed tools, remotes, reachability, env). Read-only.")
    system_prompt = "Report only what the checks show."

    async def run_task(self, task: str, context: Optional[Dict] = None,
                       chat_id: Optional[int] = None) -> SubAgentResult:
        rows = await asyncio.get_event_loop().run_in_executor(None, _checks)
        lines = ["Integration status (checked live on the Pi):"]
        for name, ok, detail in rows:
            lines.append(f"- {'OK ' if ok else 'NO '} {name}: {detail}")
        missing = [n for n, ok, _ in rows if not ok]
        lines.append("")
        lines.append("Not set up: " + ", ".join(missing) if missing else "Everything checked is set up.")
        return SubAgentResult(output="\n".join(lines), status="success", tool_calls=len(rows))


register(IntegrationmasterAgent())
