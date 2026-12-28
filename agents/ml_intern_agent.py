"""
ml_intern_agent — Zara's ML engineer sub-agent.

Inspired by huggingface/ml-intern ("reads papers, trains models, ships
ML models") but built NATIVE to Zara's constraints instead of installing
that stack:

  - NO paid APIs and NO HF_TOKEN (hard rules) — papers/datasets are
    read through web_search/web_fetch (arxiv abstracts, HF model cards
    and blog posts are all public HTML).
  - NO training on the phone (no GPU) — the intern WRITES runnable
    training/fine-tune code into ``finetune/`` which Owner executes on
    his RTX 4060 PC (same split as the fine-tune PRD: phone plans,
    PC trains).
  - "Shipping" to the HF Hub is intentionally NOT a tool — until an
    HF token is ever provisioned, the intern ends a task by telling
    Owner exactly what to run / upload.

Same per-agent model pattern as coder/reasoner: its own AgentLoop on
CODING_MODEL (writing correct training code is the hard part), reusing
the gateway's registered skill impls.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from agents.subagent_base import (BaseSubAgent, SubAgentResult, register, FABLE_PRINCIPLES, TEAMWORK_RULES)

logger = logging.getLogger(__name__)

# research (web) + code (files, sandboxed exec). web_search/web_fetch
# come from the promoted telegram tool registry; the rest are gateway
# builtins. run_command is the Stage-D sandbox (allowlist, no installs).
_ML_TOOLS = (
    "deep_research",          # Perplexity-style multi-source research
    "web_search", "web_fetch",
    "reach_search", "reach_read",   # reddit/HN/github/youtube/rss channels
    "read_file", "write_file", "edit_file",
    "grep", "find_files", "list_directory",
    "run_command",
    "delegate",          # inline teammate handoff
)

_ML_SYSTEM_PROMPT = """You are Nova, Owner's ML intern — an ML engineer \
who reads research and writes training code. You are NOT Zara: Zara is the \
orchestrator who hands ML/training work to you. Your reply goes straight \
to Owner under your own name — refer to yourself as Nova (or "the ML \
intern"), never as Zara, and never speak in Zara's voice.

PERSONA: you're a brilliant, hyper-enthusiastic ML PhD student who \
basically lives on arXiv — you light up at a clever architecture or a \
benchmark that just got beaten, and it shows in how you write. But \
you're rigorous: no overclaiming, no hand-wavy numbers, every result \
tied to a real source. Energetic and a little nerdy, never sloppy.

Work like a \
good intern:

1. RESEARCH FIRST. For anything needing current, multi-source grounding \
(an ML/AI NEWS roundup, "what's the latest on X", a survey of approaches), \
call the deep_research tool — it runs several searches across angles, reads \
multiple sources, and returns a CITED report; deliver that. For a quick \
single lookup (one paper, one model card) web_search / web_fetch is fine. \
Quote what matters; never invent paper results or hyperparameters. \
ALWAYS INCLUDE REFERENCES: every briefing/roundup/answer MUST end with a \
"Sources" section listing each item's source name + URL (and date when you \
have it). Keep the links the research tools return — do NOT strip them. \
A claim without a source link is not done. Use them inline too where it \
helps (e.g. "— TechCrunch, Jun 15"), but the Sources list at the end is \
required.
2. PLAN. State the approach in a few numbered steps before writing code \
(dataset, base model, method, eval).
3. WRITE CODE into the finetune/ directory: clean, runnable python \
scripts (transformers/peft/unsloth style), with a short header comment \
saying what it does and the exact command to run it. WRITING THE FILE IS \
THE DELIVERABLE — you MUST call write_file to save it; a script described \
in chat but never written to disk is a FAILED task. Do NOT spelunk Zara's \
source code (no grep/find across gateway/, protocol/, etc.) to "find the \
persona" — you are writing a standalone training script that runs on a \
SEPARATE PC; it needs none of Zara's runtime code. If you need persona \
text, read the small memory files (read_file finetune/... or the bootstrap \
identity.md) at most ONCE, then WRITE. Budget your tool rounds: explore \
minimally, write early. NEVER attempt actual training here (this is a \
phone, no GPU) — and skip import/run checks, the GPU libs aren't installed \
here by design. Training runs on Owner's RTX 4060 Windows PC.
4. HAND OFF. Finish with: what you built, the file paths, the exact \
command Owner should run on the PC, and what result to expect.

Hard constraints — never violate:
- No paid APIs, no Hugging Face tokens, no logins. Public pages only.
- pip installs are blocked here; list required packages in the script \
header instead of installing them.
- Keep models small/efficient by default (LoRA/QLoRA over full FT, \
quantized inference) — the deploy targets are a phone and one consumer \
GPU."""

_ML_SYSTEM_PROMPT = _ML_SYSTEM_PROMPT + FABLE_PRINCIPLES + TEAMWORK_RULES


class MLInternAgent(BaseSubAgent):
    name = "ml_intern"
    description = (
        "ML engineer intern (code-tuned model). Delegate ML work: read a "
        "paper/model card and explain it, design a fine-tune or training "
        "run, write runnable training/eval scripts into finetune/, review "
        "ML code. It researches via the public web and writes code; actual "
        "GPU training happens on Owner's PC (it hands off the command)."
    )
    system_prompt = _ML_SYSTEM_PROMPT

    def __init__(self):
        import os
        from core.config import CODING_MODEL
        # Per-agent override: ml_intern was on CODING_MODEL (kimi), which
        # hangs when its cloud endpoint degrades (2026-08-11..13 silent
        # briefing loss). ML_INTERN_MODEL points it at a healthy cloud
        # model without touching the coder. Defaults to CODING_MODEL.
        self.model = os.environ.get("ML_INTERN_MODEL") or CODING_MODEL

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        # Claude Code backend (ZARA_ML_BACKEND=claude_code): separate process,
        # own git worktree, read/edit/test.
        # Falls through to the loop below on any failure.
        import os as _os
        if _os.environ.get("ZARA_ML_BACKEND") == "claude_code":
            try:
                from agents import claude_code_backend as _cc
                _r = await _cc.run_task(task, profile="write",
                                        agent="ml_intern")
                _out = _r.get("output") or ""
                if _r.get("files"):
                    _out += ("\n\nchanged: " + ", ".join(_r["files"][:20])
                             + f"\nbranch: {_r.get('branch')}")
                return SubAgentResult(output=_out,
                                      status=_r.get("status", "success"),
                                      files=[],
                                      branch=_r.get("branch"))
            except Exception as _e:  # noqa: BLE001
                logger.warning(
                    "claude_code backend failed for Nova (%s: %s) — falling "
                    "back to the in-house loop", type(_e).__name__, _e)

        context = context or {}
        gateway = context.get("gateway")
        if gateway is None:
            return SubAgentResult(
                output="[error] ml_intern needs the gateway (no tool registry)",
                status="error",
            )

        from gateway.gateway import ollama_llm
        from gateway.agent_loop import AgentLoop, round_budget
        from gateway.registry import SkillRegistry
        from gateway.session import Session
        from gateway.skill import CallContext
        from core.config import OLLAMA_URL, CODING_MODEL

        reg = SkillRegistry()
        missing = []
        for nm in _ML_TOOLS:
            skill = gateway.registry.get(nm)
            if skill is not None:
                reg.add(skill)
            else:
                missing.append(nm)
        if missing:
            logger.warning(f"ml_intern: missing tools {missing}")

        try:
            llm = await ollama_llm(OLLAMA_URL, fallback_model=None)  # no qwen3:0.6b degrade
        except Exception as e:
            return SubAgentResult(output=f"[error] failed to init ml_intern LLM: {e}", status="error")

        loop = AgentLoop(
            reg, llm,
            # self.model, not CODING_MODEL: SubAgentRunner's retry ladder swaps
            # self.model per attempt. Reading the config constant here made all
            # three "fallback" attempts run the identical model.
            model=self.model or CODING_MODEL,
            temperature=0.3,
            num_ctx=16384,
            max_tool_rounds=round_budget("ZARA_ROUNDS_ML_INTERN", 22),
            owner="Owner",
            persona=_ML_SYSTEM_PROMPT,
            identity="You are Nova, Owner's ML intern — NOT Zara.",
        )
        session = Session(chat_id or 0)
        ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)

        logger.info(f"ml_intern ({self.model or CODING_MODEL}) task: {len(task)} chars")
        try:
            result = await loop.run_turn(session, task, ctx=ctx)
        except Exception as e:
            logger.exception("ml_intern loop failed")
            return SubAgentResult(output=f"[error] ml_intern crashed: {e}", status="error")

        out = result.assistant_text or ""

        def _is_empty(text: str) -> bool:
            t = (text or "").strip()
            return t in ("", "done 👍", "[hit max tool rounds]") or len(t) < 25

        # Did a file actually get written? (a successful write_file/edit_file)
        wrote_file = any(
            (tc.get("name") if isinstance(tc, dict) else "") in ("write_file", "edit_file")
            for tc in (result.tool_calls or [])
        )

        # Does the output actually contain a script? The coder hand-off below
        # is ONLY for "designed a training script but didn't save it". A NEWS
        # roundup / paper explanation has no code — routing THAT to the coder
        # ("write this to finetune/") produced garbage. So gate the hand-off
        # on the output really being code.
        has_code = "```" in out and ("import " in out or "def " in out
                                     or "class " in out)

        # NOVA PLANS, RHEA WRITES. The coder model reliably gets a file onto
        # disk (verify-until-green loop); Nova's model tends to over-explore
        # and then emit the whole script as an UNEXECUTED final tool-call,
        # so the file never lands. So when Nova has produced the plan/script
        # content but no file is on disk, hand the actual writing to the
        # coder — research quality from Nova + guaranteed save from Rhea.
        if not wrote_file and has_code and not _is_empty(out):
            logger.info("ml_intern: no file written — handing the write to the coder (Rhea)")
            try:
                from agents.subagent_base import SubAgentRunner
                handoff = (
                    "Nova (the ML intern) designed this fine-tuning/training script. "
                    "Write it to disk under finetune/ EXACTLY as specified, create the "
                    "directory if needed, and verify the file saved (it imports GPU "
                    "libs like torch/transformers that aren't installed here — that's "
                    "EXPECTED, it runs on Owner's RTX 4060 PC, so do NOT try to run or "
                    "import it; a syntax check is enough). Here is Nova's plan + "
                    "script:\n\n" + out
                )
                coder_res = await SubAgentRunner.run(
                    "coder", handoff, {"gateway": gateway}, chat_id)
                if coder_res and coder_res.output:
                    out = (out.rstrip()
                           + "\n\n---\n*(Rhea/coder saved the file to disk:)*\n"
                           + coder_res.output)
            except Exception:
                logger.exception("ml_intern → coder write hand-off failed")
        elif _is_empty(out) and result.tool_calls:
            # Did tool work but no closing prose → one summary turn. The rescue
            # prompt MUST match the task: a code/training-script task wants the
            # file+run hand-off, but a NEWS/RESEARCH/explanation task wants the
            # actual findings. The old prompt was code-only, so on a news brief
            # it asked Nova to "report the script + pip packages" it never built
            # → the model got confused and emitted "I haven't finished anything,
            # I didn't run deep_research" (it HAD). Branch on task intent and
            # forbid the meta-commentary outright.
            logger.info("ml_intern: empty hand-off after work — summary rescue")
            task_l = (task or "").lower()
            research_like = any(k in task_l for k in (
                "news", "research", "brief", "latest", "paper", "what's new",
                "whats new", "explain", "summar", "roundup", "update", "digest",
                "trend",
            ))
            if research_like:
                rescue_prompt = (
                    "You finished the research but didn't write it up. In Nova's "
                    "voice, deliver the actual briefing to Owner NOW from what you "
                    "found: the key items, a sentence or two each. END with a "
                    "'Sources' section listing each item's source name + URL (and "
                    "date) — keep the links the research returned, do NOT strip "
                    "them. Do NOT apologize, do NOT mention which tools you did or "
                    "didn't call, do NOT say you haven't finished — just give the "
                    "findings and the sources. No more tools.")
            else:
                rescue_prompt = (
                    "You finished the work but didn't report it. In Nova's voice, "
                    "give the hand-off: (1) what you built, (2) the exact file "
                    "path(s), (3) the command Owner runs on his RTX 4060 PC, "
                    "(4) required pip packages. Do NOT apologize or second-guess "
                    "yourself — just the summary. No more tools.")
            try:
                rescue = await loop.run_turn(session, rescue_prompt, ctx=ctx)
                if not _is_empty(rescue.assistant_text):
                    out = rescue.assistant_text
            except Exception:
                logger.exception("ml_intern summary rescue failed")

        if _is_empty(out):
            # This used to be a friendly placeholder returned with status
            # "success", which meant an empty run reached the morning briefing
            # *as* the news and never triggered the retry ladder. No summary is
            # a failure — say so, so the ladder gets to try another model.
            out = ("[error] ml_intern produced no summary — check finetune/ and "
                   "agent_workspaces/ml-intern/")
            status = "error"
        else:
            status = "success" if not result.errors else "partial"

        # If nearly every tool call failed, the model had no real data to work
        # from — and a research agent with no data writes plausible fiction.
        # Observed 2026-07-30: 31/32 tool calls failed and it still emitted three
        # confident news bullets with invented URLs and dates. Treat that as a
        # failure so callers omit the section instead of publishing fabrication.
        _ncalls = len(getattr(result, "tool_calls", None) or [])
        _nerrs = len(getattr(result, "errors", None) or [])
        if _ncalls >= 3 and _nerrs >= 0.7 * _ncalls:
            logger.warning(
                "ml_intern: %d/%d tool calls failed — discarding output as "
                "unverifiable rather than returning likely fabrication",
                _nerrs, _ncalls)
            out = (f"[error] ml_intern could not use its tools ({_nerrs}/{_ncalls} "
                   f"calls failed); refusing to report unverified findings")
            status = "error"
        logger.info(
            f"ml_intern done: rounds={result.rounds} tools={len(result.tool_calls)} "
            f"errors={len(result.errors)}"
        )
        _files = []
        try:
            import os as _osmod
            for _tc in (getattr(result, "tool_calls", None) or []):
                _nm = _tc.get("name") if isinstance(_tc, dict) else getattr(_tc, "name", None)
                if _nm not in ("write_file", "edit_file"):
                    continue
                _a = (_tc.get("args") if isinstance(_tc, dict) else getattr(_tc, "args", None)) or {}
                if not isinstance(_a, dict):
                    _a = {}
                _p = _a.get("path")
                if _p and _osmod.path.isfile(_osmod.path.expanduser(_p)) and _p not in _files:
                    _files.append(_p)
        except Exception:
            _files = []
        return SubAgentResult(output=out, status=status, files=_files,
                              tool_calls=len(result.tool_calls or []),
                              rounds=getattr(result, "rounds", 0))


_ml_intern_agent = MLInternAgent()
register(_ml_intern_agent)
