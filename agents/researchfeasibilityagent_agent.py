"""Research & feasibility sub-agent (rebuilt 2026-11-06).

The previous version was a placeholder that never returned anything. This one
does real work: web search for grounding, then one reasoning pass that must
show its numbers and cite the sources it was given."""
import asyncio
import logging
from typing import Dict, Optional

from agents.subagent_base import BaseSubAgent, SubAgentResult, register

logger = logging.getLogger(__name__)


class ResearchfeasibilityagentAgent(BaseSubAgent):
    name = "researchfeasibilityagent"
    description = ("Technical feasibility checks for AI/ML ideas: memory/compute math, "
                   "hardware fit, bottlenecks, grounded in a web search.")
    system_prompt = (
        "You are a precise technical feasibility analyst. Show the arithmetic "
        "(parameters x bytes, KV cache, bandwidth, throughput) step by step. "
        "Use ONLY the sources provided for factual claims and cite them by number. "
        "If the sources do not settle a fact, say it is an estimate. End with a "
        "one-line verdict: FEASIBLE / FEASIBLE WITH CAVEATS / NOT FEASIBLE.")

    async def run_task(self, task: str, context: Optional[Dict] = None,
                       chat_id: Optional[int] = None) -> SubAgentResult:
        ctx = context or {}
        query = (ctx.get("task_raw") or task).strip()
        sources = ""
        try:
            from utils.web_utils import web_search
            sources = await asyncio.get_event_loop().run_in_executor(
                None, web_search, query[:200], 5)
        except Exception as e:  # noqa: BLE001
            logger.warning("feasibility: web search failed: %s", e)
        prompt = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": (
                f"Question:\n{query}\n\nSources (numbered):\n{sources or '(search returned nothing; mark facts as estimates)'}")},
        ]
        try:
            out = (await self._llm_async(prompt, temperature=0.2) or "").strip()
        except Exception as e:  # noqa: BLE001
            return SubAgentResult(output=f"[error] feasibility model call failed: {e}", status="error")
        if not out:
            return SubAgentResult(output="[error] model returned nothing", status="error")
        return SubAgentResult(output=out, status="success", tool_calls=1)  # the web search attempt is the tool call, even if empty


register(ResearchfeasibilityagentAgent())
