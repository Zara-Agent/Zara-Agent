"""Throwaway: run reasoner + recruiter + coder with tool-using tasks to
surface the real-payload failures Owner hit on 2026-06-12 night
(minimax-m2:cloud 500s mid-run -> '[partial] having trouble thinking')."""
import asyncio, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gateway.gateway import Gateway, GatewayConfig, ollama_llm
from agents.subagent_base import SubAgentRunner
import agents.coding_agent, agents.reasoning_agent, agents.hiring_agent
from core.config import OLLAMA_URL, REASONING_MODEL, CODING_MODEL

async def main():
    print(f"REASONING_MODEL={REASONING_MODEL}  CODING_MODEL={CODING_MODEL}")
    llm = await ollama_llm(OLLAMA_URL)
    gw = Gateway(GatewayConfig(model="gemma4:31b-cloud"), llm)

    print("\n===== REASONER (tool-using task) =====")
    try:
        r = await SubAgentRunner.run(
            "reasoner",
            "List the top-level directories of this project, then reason about "
            "which three modules matter most for reliability and why. Keep it short.",
            {"gateway": gw}, 1)
        print("status:", r.status, "| output:", (r.output or "")[:400])
    except Exception:
        traceback.print_exc()

    print("\n===== RECRUITER (tool-using task) =====")
    try:
        r = await SubAgentRunner.run(
            "recruiter",
            "List the files in the project root and tell me if you can see any "
            "resume PDFs to score. Do not write a report, just answer.",
            {"gateway": gw}, 1)
        print("status:", r.status, "| output:", (r.output or "")[:400])
    except Exception:
        traceback.print_exc()

    print("\n===== CODER (tool-using task) =====")
    try:
        r = await SubAgentRunner.run(
            "coder",
            "Read core/config.py and report what REASONING_MODEL and CODING_MODEL "
            "are set to. No edits.",
            {"gateway": gw}, 1)
        print("status:", r.status, "| output:", (r.output or "")[:400])
    except Exception:
        traceback.print_exc()

asyncio.run(main())
