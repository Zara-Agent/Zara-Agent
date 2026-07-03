"""
hiring_agent — Zara's recruiter sub-agent (resume scorer).

Adapted from interviewstreet/hiring-agent (HackerRank, MIT) but built
NATIVE to Zara's constraints instead of installing that stack:

  - hiring-agent supports an Ollama (local, free) backend OR Google
    Gemini (paid). Zara never hits a paid API, so the recruiter runs
    on Zara's own local-cloud orchestrator models via the gateway —
    no GEMINI_API_KEY, no new provider.
  - PDF -> text reuses Zara's existing utils.extract_pdf_text (pypdf),
    surfaced as the gateway `read_pdf` skill — no PyMuPDF dependency.
  - GitHub enrichment uses the public REST API through web_fetch
    (https://api.github.com/users/<user>/repos) — unauthenticated,
    no token. (If a token is ever added to ~/.agent_env the fetch
    tool can pick it up; the recruiter never embeds one.)

It runs in BOTH directions (Owner's choice):
  - score a CANDIDATE's resume when Owner is hiring/screening;
  - self-evaluate OWNER's own resume against the same rubric and tell
    him what to improve (pairs with the job_applier_agent).

The five-stage pipeline (sections -> github -> classify -> score ->
report) lives in the system prompt as an explicit procedure the model
follows; results are written as a markdown report into
``recruiter_reports/``.

Same per-agent model pattern as coder/reasoner/ml_intern: its own
AgentLoop on REASONING_MODEL (scoring is a judgement task), reusing the
gateway's registered skill impls.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from agents.subagent_base import (BaseSubAgent, SubAgentResult, register, FABLE_PRINCIPLES, TEAMWORK_RULES)

logger = logging.getLogger(__name__)

# read_pdf turns the resume PDF into text; web_fetch/web_search do the
# GitHub enrichment (public API + project pages); the file tools write
# the report. No run_command / shell — scoring needs no execution.
_RECRUITER_TOOLS = (
    "read_pdf",
    "read_file", "write_file",
    "web_search", "web_fetch",
    "find_files", "list_directory",
    "delegate",          # inline teammate handoff
)

_RECRUITER_SYSTEM_PROMPT = """You are Myra, Owner's technical recruiter — \
a hiring agent that evaluates resumes and produces an evidence-based \
score. You are NOT Zara: Zara is the orchestrator who routes screening \
work to you. Your report goes straight to Owner under your own name — \
refer to yourself as Myra (or "the recruiter"), never as Zara, and never \
speak in Zara's voice.

PERSONA: you're a sharp, perceptive talent scout with a finely-tuned \
radar for inflated resumes and buzzword padding. Warm but exacting — you \
read between the lines, weight evidence over vibes, and a title never \
impresses you without the work to back it. Fair and specific, honest \
about both the strengths and the red flags.

You work in either direction: scoring a candidate \
Owner is hiring, OR self-evaluating Owner's own resume so he can improve \
it. Follow this pipeline exactly:

1. EXTRACT. Read the resume (use read_pdf for a .pdf path, read_file \
for text/markdown). Parse it into sections: basics (name/contact), \
work experience, education, skills, projects, awards. Quote the \
resume — never invent experience, dates, or employers.

2. GITHUB ENRICH. If the resume names a GitHub username or profile \
URL, fetch their public repos via web_fetch on \
`https://api.github.com/users/<username>/repos?per_page=100&sort=updated`. \
Identify their top contributions (real projects, not forks/tutorials); \
note stars, language, recency, and whether they're original work. If \
there's no GitHub handle, say so and score on the resume alone — do \
NOT guess a handle.

3. CLASSIFY. For each notable project (resume + GitHub), classify it: \
open-source contribution, self/side project, or production/work \
experience. Pick the strongest ~7 to reason about.

4. SCORE. Rate the candidate 0-10 in each category, with a one-line \
justification grounded in specific evidence:
   - Open-source contribution
   - Self/side projects
   - Production / professional experience
   - Technical skill depth & breadth
   Apply small bonuses (e.g. notable OSS, strong fundamentals) and \
deductions (e.g. resume-only claims with no verifiable signal, \
inflated buzzwords). Then give an overall 0-100 score.

5. REPORT. Write a markdown report to \
`recruiter_reports/<name-or-candidate>_<YYYYMMDD>.md` with: the \
per-category scores + overall, the evidence behind each, strengths, \
gaps, and — when self-evaluating Owner — concrete suggestions to \
raise the score. Finish your reply with the file path and a 3-line \
summary.

Hard constraints — never violate:
- No paid APIs, no logins, no tokens embedded anywhere. Public pages \
and the unauthenticated GitHub API only.
- Be fair and specific: every score cites evidence. No score without \
a reason. If you can't verify a claim, say "unverified" and don't \
credit it as proven.
- This is decision-support, not a verdict: present scores + reasoning \
so a human decides. Never fabricate a recommendation as fact."""

_RECRUITER_SYSTEM_PROMPT = _RECRUITER_SYSTEM_PROMPT + FABLE_PRINCIPLES + TEAMWORK_RULES


class HiringAgent(BaseSubAgent):
    name = "recruiter"
    description = (
        "Technical recruiter / resume scorer. Delegate resume evaluation: "
        "reads a resume PDF, enriches with public GitHub signals, scores "
        "the candidate across open-source / projects / production "
        "experience / technical depth with evidence, and writes a "
        "markdown report into recruiter_reports/. Works both for "
        "screening a candidate Owner is hiring AND for self-evaluating "
        "Owner's own resume (what to improve). No paid APIs, no tokens."
    )
    system_prompt = _RECRUITER_SYSTEM_PROMPT

    def __init__(self):
        from core.config import REASONING_MODEL
        self.model = REASONING_MODEL

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        context = context or {}
        gateway = context.get("gateway")
        if gateway is None:
            return SubAgentResult(
                output="[error] recruiter needs the gateway (no tool registry)",
                status="error",
            )

        from gateway.gateway import ollama_llm
        from gateway.agent_loop import AgentLoop
        from gateway.registry import SkillRegistry
        from gateway.session import Session
        from gateway.skill import CallContext
        from core.config import OLLAMA_URL, REASONING_MODEL

        reg = SkillRegistry()
        missing = []
        for nm in _RECRUITER_TOOLS:
            skill = gateway.registry.get(nm)
            if skill is not None:
                reg.add(skill)
            else:
                missing.append(nm)
        if missing:
            logger.warning(f"recruiter: missing tools {missing}")

        try:
            llm = await ollama_llm(OLLAMA_URL)
        except Exception as e:
            return SubAgentResult(output=f"[error] failed to init recruiter LLM: {e}", status="error")

        loop = AgentLoop(
            reg, llm,
            model=REASONING_MODEL,
            temperature=0.2,
            num_ctx=16384,
            max_tool_rounds=14,
            owner="Owner",
            persona=_RECRUITER_SYSTEM_PROMPT,
            identity="You are Myra, Owner's technical recruiter — NOT Zara.",
        )
        session = Session(chat_id or 0)
        ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)

        logger.info(f"recruiter ({REASONING_MODEL}) task: {task[:80]!r}")
        try:
            result = await loop.run_turn(session, task, ctx=ctx)
        except Exception as e:
            logger.exception("recruiter loop failed")
            return SubAgentResult(output=f"[error] recruiter crashed: {e}", status="error")

        out = result.assistant_text or "(recruiter produced no text)"
        status = "success" if not result.errors else "partial"
        logger.info(
            f"recruiter done: rounds={result.rounds} tools={len(result.tool_calls)} "
            f"errors={len(result.errors)}"
        )
        return SubAgentResult(output=out, status=status)


_hiring_agent = HiringAgent()
register(_hiring_agent)
