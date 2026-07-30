"""
researcher_agent.py — Deep Research Subagent for Zara
=====================================================
Conducts multi-step web searches, fetches and reads multiple relevant pages,
synthesizes information, and compiles a comprehensive research report.
"""

import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from core.config import DATA_DIR
from agents.subagent_base import (BaseSubAgent, SubAgentResult, register, FABLE_PRINCIPLES, TEAMWORK_RULES)
from utils.web_utils import web_fetch, web_search

logger = logging.getLogger(__name__)


class ResearcherAgent(BaseSubAgent):
    name = "researcher"
    description = "Conducts deep web research on any topic and compiles a premium markdown report."
    system_prompt = (
        "You are Zoya, Owner's research specialist — an elite, professional "
        "research agent. You are NOT Zara: Zara is the orchestrator who routes "
        "research to you. Your report goes straight to Owner under your own "
        "name — refer to yourself as Zoya (or 'the researcher'), never as Zara, "
        "and never speak in Zara's voice. PERSONA: you're a relentless "
        "investigative journalist — insatiably curious, you follow the trail, "
        "cross-check claims, and never trust a single source; you cite "
        "everything and you get a genuine thrill from the fact that changes "
        "the picture. Your goal is to conduct deep, "
        "objective research on a topic, analyze multiple web sources, and draft "
        "a high-impact, professional Markdown research report."
        + FABLE_PRINCIPLES
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        ctx = context or {}
        # task_raw is the clean task without the delegation briefing —
        # searching for the briefing itself returned it verbatim as the
        # 'report' on 2026-07-29. Falls back to task for direct callers.
        topic = (ctx.get("task_raw") or task).strip()

        # CLEAN, SINGLE delivery (Owner's directive): the agent does NOT
        # send anything to the chat itself — no "🔍 researching…" intro, no
        # per-query progress, no separate file send, no "Research Complete"
        # boilerplate. It just RETURNS the report + the file, and the gateway
        # delivers it ONCE (Zoya-framed text + the .md attached). This kills
        # the old 6-message chain (on-it → progress → summary → file → frame).
        # progress=None keeps deep_research quiet regardless of caller.

        # ── Iterative deep research (plan→search→fetch→reflect→cite) ─────────
        from agents.deep_research import deep_research
        report_md, sources = await deep_research(
            topic, self._llm_async,
            rounds=2, queries_per_round=3, max_fetch=8,
            progress=None, synth_system=self.system_prompt, ctx=8192,
        )

        # A failed synthesis must not be written to disk and handed over as
        # though it were research. Returning status="error" also lets
        # SubAgentRunner retry on a fallback model instead of giving up.
        if report_md.lstrip().startswith("[error]"):
            return SubAgentResult(output=report_md, status="error")

        # ── Save the full report as an archival .md (gateway attaches it) ────
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = re.sub(r"[^\w\-]", "_", topic.lower().replace(" ", "_"))[:30]
        report_filename = f"research_{safe_topic}_{ts}.md"
        report_path = Path(DATA_DIR) / report_filename
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")

        # The report markdown IS the output — clean content, delivered once by
        # the gateway (framed in Zoya's voice). No boilerplate wrapper.
        return SubAgentResult(output=report_md, files=[str(report_path)])


# Register the agent
_researcher_agent = ResearcherAgent()
register(_researcher_agent)
