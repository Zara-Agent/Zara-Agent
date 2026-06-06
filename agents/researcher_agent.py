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
from agents.subagent_base import BaseSubAgent, SubAgentResult, register
from utils.web_utils import web_fetch, web_search

logger = logging.getLogger(__name__)


class ResearcherAgent(BaseSubAgent):
    name = "researcher"
    description = "Conducts deep web research on any topic and compiles a premium markdown report."
    system_prompt = (
        "You are an elite, professional Research Agent. Your goal is to conduct "
        "deep, objective research on a topic, analyze multiple web sources, "
        "and draft a high-impact, professional Markdown research report."
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        ctx = context or {}
        topic = task.strip()
        files_sent = []

        if chat_id:
            await self.send_to_telegram(chat_id, f"🔍 **Deep Researcher starting up...**\nTopic: `{topic}`")

        # ── Step 1: Generate search queries ──────────────────────────────────
        query_prompt = [
            {
                "role": "system",
                "content": (
                    "You are a research planner. Based on the user's research topic, "
                    "generate 2 distinct, highly specific search queries that will yield high-quality, "
                    "informative websites. Return a JSON list of strings only. No extra text."
                ),
            },
            {"role": "user", "content": f"Topic: {topic}"},
        ]
        
        raw_queries = await self._llm_async(query_prompt, temperature=0.3)
        try:
            raw_queries = re.sub(r"```json|```", "", raw_queries).strip()
            queries = json.loads(raw_queries)
            if not isinstance(queries, list) or not queries:
                queries = [topic, f"{topic} latest research"]
        except Exception:
            queries = [topic, f"{topic} overview details"]

        # ── Step 2: Run web searches ─────────────────────────────────────────
        search_results = []
        urls_to_fetch = []

        for q in queries[:2]:
            if chat_id:
                await self.send_to_telegram(chat_id, f"📡 Searching web for: `{q}`...")
            
            loop = asyncio.get_event_loop()
            res = await loop.run_in_executor(None, web_search, q, 4)
            search_results.append(res)
            
            # Extract URLs
            found_urls = re.findall(r"https?://[^\s\)]+", res)
            for url in found_urls:
                url_clean = url.strip().rstrip(".,")
                if url_clean not in urls_to_fetch:
                    urls_to_fetch.append(url_clean)
            
            await asyncio.sleep(0.5)

        # ── Step 3: Fetch and read top pages ─────────────────────────────────
        summaries = []
        for url in urls_to_fetch[:3]:
            if chat_id:
                await self.send_to_telegram(chat_id, f"📖 Fetching and reading source:\n🔗 {url}")
            
            loop = asyncio.get_event_loop()
            page_summary = await loop.run_in_executor(None, web_fetch, url, f"Research about {topic}")
            summaries.append(page_summary)
            await asyncio.sleep(0.5)

        if not summaries:
            # Fallback to search snippets if fetching failed
            summaries = search_results

        # ── Step 4: Synthesize deep markdown report ─────────────────────────
        if chat_id:
            await self.send_to_telegram(chat_id, "✍️ Synthesizing all sources and compiling your research report...")

        sources_block = "\n\n".join(summaries)
        report_prompt = [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": (
                    f"Create an extensive, premium Markdown research report on the topic: **{topic}**.\n\n"
                    f"Use the following collected web summaries as your core sources:\n"
                    f"{sources_block[:12000]}\n\n"
                    "Structure your report beautifully with the following sections:\n"
                    "1. # [Topic Title]\n"
                    "2. ## Executive Summary\n"
                    "3. ## Detailed Analysis (break into subsections)\n"
                    "4. ## Current Trends & Developments\n"
                    "5. ## Advantages vs Disadvantages (or Key Challenges)\n"
                    "6. ## Conclusion & Recommendations\n"
                    "7. ## Sources & References (list URLs used)\n\n"
                    "Keep the tone objective, analytical, and highly professional. "
                    "Output ONLY the markdown report. Do not add conversational intro/outro text."
                ),
            },
        ]

        report_md = await self._llm_async(report_prompt, temperature=0.5, ctx=8192)

        # ── Step 5: Save report and send ─────────────────────────────────────
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = re.sub(r"[^\w\-]", "_", topic.lower().replace(" ", "_"))[:30]
        report_filename = f"research_{safe_topic}_{ts}.md"
        report_path = Path(DATA_DIR) / report_filename
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")

        if chat_id:
            await self.send_file_to_telegram(
                chat_id, str(report_path), f"📊 Comprehensive Research Report on {topic}"
            )
        files_sent.append(str(report_path))

        # ── Step 6: Generate Telegram Executive Summary ──────────────────────
        summary_prompt = [
            {
                "role": "system",
                "content": "You are a concise executive assistant. Write a short, bulleted 3-sentence summary of the research report.",
            },
            {"role": "user", "content": report_md},
        ]
        telegram_summary = await self._llm_async(summary_prompt, temperature=0.5)

        final_msg = (
            f"📊 **Research Complete!**\n\n"
            f"**Executive Summary:**\n{telegram_summary}\n\n"
            f"📝 The full report has been compiled and sent as a markdown file: `{report_filename}`."
        )

        return SubAgentResult(output=final_msg, files=files_sent)


# Register the agent
_researcher_agent = ResearcherAgent()
register(_researcher_agent)
