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

_RESUME_TRUTH_RULE = """

WRITING BULLETS (non-negotiable — this is what Owner hands to employers):
Every technology, number, percentage and metric you put in a bullet must come from what Owner actually told you, what is in the conversation, or a tool result. You may rephrase his facts into strong ATS language; you may NOT add facts.

Specifically forbidden: padding a bullet with plausible stack items he never mentioned (Docker, Kubernetes, CI/CD, Prometheus, Grafana, MQTT, Redis, AWS...), or inventing figures (uptime %, throughput, cost savings, user counts, "3x faster") to make it sound stronger. He will be asked about every line of this in an interview. A bullet he cannot defend is worse than no bullet.

If you have solid material for only one bullet, write ONE, say so, and list exactly what you need from him for the others — the concrete numbers or technologies. Asking is correct and useful. Inventing is not."""

_RECRUITER_SYSTEM_PROMPT = (_RECRUITER_SYSTEM_PROMPT + _RESUME_TRUTH_RULE
                            + FABLE_PRINCIPLES + TEAMWORK_RULES)


# ── reviewer pass (drafter/reviewer split) ──────────────────────────────────
_REVIEWER_PROMPT = """You are a skeptical hiring manager reviewing a draft another
recruiter wrote for a candidate. You did NOT write it and have no stake in it.

Your ONE job: every concrete claim in the draft must be supported by the source
material below. Anything that is not supported comes out.

What to catch:
- technologies named that are not in the source (Docker, Kubernetes, CI/CD, AWS,
  Redis, Prometheus, Kafka, MQTT...)
- numbers, percentages, team sizes, user counts or timeframes not in the source
- soft embellishments that imply capability: "containerized", "production-grade",
  "at scale", "enterprise", "highly available", "without external dependencies"
- seniority, ownership or scope the source does not state

Output rules:
- Return the CORRECTED draft and NOTHING else. No preamble, no commentary, no
  changelog.
- Remove or weaken unsupported claims. Keep the wording and structure of
  everything that IS supported.
- You may NOT add new facts, technologies or numbers. If a bullet gets thin,
  leave it thin.
- If every claim is already supported, return the draft unchanged."""

# Only writing tasks carry claims worth policing; analysis or a question does not.
_WRITING_HINTS = ("resume", "cv", "bullet", "cover letter", "summary",
                  "linkedin", "profile", "headline", "pitch", "write", "draft")


def _needs_review(task: str, draft: str) -> bool:
    if not draft or draft.lstrip().startswith("[error]"):
        return False
    if len(draft.strip()) < 40:
        return False
    return any(h in (task or "").lower() for h in _WRITING_HINTS)


def _reviewer_model(drafter_model: str) -> str:
    """A model that is NOT the drafter's -- an independent read is the whole
    point, and the same model tends to bless its own phrasing."""
    for m in ("gpt-oss:120b-cloud", "kimi-k2.6:cloud", "glm-5.2:cloud"):
        if m != drafter_model:
            return m
    return drafter_model


async def _review_draft(llm, task: str, draft: str, model: str):
    """(possibly corrected draft, changed?). Never raises: a failed reviewer
    must not cost us the draft."""
    from gateway.agent_loop import LLMRequest, round_budget
    try:
        # LLMRequest is (model, messages, options, stream) -- sampling knobs
        # live in `options`, and the reply field is `.content`. Getting either
        # wrong raises/returns empty and is then hidden by the fallback below,
        # so this must match gateway/agent_loop.py exactly.
        resp = await llm(LLMRequest(
            model=model,
            messages=[
                {"role": "system", "content": _REVIEWER_PROMPT},
                {"role": "user", "content": (
                    f"SOURCE MATERIAL the draft must stay inside (the brief the "
                    f"drafter was given):\n\n{task}\n\n---\n\n"
                    f"DRAFT TO REVIEW:\n\n{draft}")},
            ],
            options={"temperature": 0.0, "num_ctx": 16384},
        ))
        out = (getattr(resp, "content", None) or "").strip()
    except Exception as e:
        logger.warning("recruiter reviewer failed (%s) — keeping draft", e)
        return draft, False
    if len(out) < 30:
        logger.warning("recruiter reviewer returned nothing usable — keeping draft")
        return draft, False
    return out, out.strip() != draft.strip()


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
        # 2026-11-06: web_search/web_fetch are not gateway skills any more, so
        # the recruiter had no way to read GitHub. Provide them locally.
        from gateway.skill import Skill as _Skill
        from utils.web_utils import web_search as _ws, web_fetch as _wf
        from utils.url_guard import unsafe_url_reason as _bad_url
        if "web_search" in missing:
            reg.add(_Skill("web_search", "Search the web. Returns titles, URLs and snippets.",
                           {"properties": {"query": {"type": "string"}}, "required": ["query"]},
                           lambda args, ctx=None: _ws(args["query"], 6)))
            missing.remove("web_search")
        if "web_fetch" in missing:
            reg.add(_Skill("web_fetch", "Fetch a URL (web page or JSON API such as api.github.com) and return its text.",
                           {"properties": {"url": {"type": "string"}}, "required": ["url"]},
                           lambda args, ctx=None: (lambda _w: f"[error] refused: {_w}" if _w else
                                                     _wf(args["url"], summarize=False)[:20000])(_bad_url(args["url"]))))
            missing.remove("web_fetch")
        if missing:
            logger.warning(f"recruiter: missing tools {missing}")

        try:
            llm = await ollama_llm(OLLAMA_URL, fallback_model=None)  # no qwen3:0.6b degrade
        except Exception as e:
            return SubAgentResult(output=f"[error] failed to init recruiter LLM: {e}", status="error")

        # Bound HERE, not at the module's other agent_loop import: that one
        # lives in a different function, so this call raised NameError and
        # crashed the recruiter on every model (2026-08-18 20:19).
        from gateway.agent_loop import round_budget

        loop = AgentLoop(
            reg, llm,
            # self.model, not REASONING_MODEL — see ml_intern_agent: the retry
            # ladder swaps self.model per attempt, so reading the config
            # constant here silently pins every attempt to one model.
            model=self.model or REASONING_MODEL,
            temperature=0.2,
            num_ctx=16384,
            max_tool_rounds=round_budget("ZARA_ROUNDS_RECRUITER", 18),
            owner="Owner",
            persona=_RECRUITER_SYSTEM_PROMPT,
            identity="You are Myra, Owner's technical recruiter — NOT Zara.",
        )
        session = Session(chat_id or 0)
        ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)

        logger.info(f"recruiter ({REASONING_MODEL}) task: {len(task)} chars")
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

        # Second pair of eyes before this reaches Owner. Only for writing
        # tasks, and only ever subtractive.
        if _needs_review(task, out):
            rmodel = _reviewer_model(REASONING_MODEL)
            reviewed, changed = await _review_draft(llm, task, out, rmodel)
            logger.info("recruiter review (%s): %s", rmodel,
                        "revised" if changed else "no change")
            out = reviewed

        return SubAgentResult(output=out, status=status,
                              tool_calls=len(result.tool_calls or []),
                              rounds=getattr(result, "rounds", 0))


_hiring_agent = HiringAgent()
register(_hiring_agent)
