"""
reasoning_agent — a deep-thinking sub-agent on a strong reasoning model
(REASONING_MODEL = glm-4.6:cloud by default).

Zara (gemma, the orchestrator) delegates HARD non-coding problems here:
multi-step analysis, planning, trade-off evaluation, "think carefully
about X", debugging logic (without editing files), math/logic puzzles.
It runs its own AgentLoop on the reasoning model with READ-ONLY tools
(read_file / grep / list_directory / find_files) so it can ground its
reasoning in real files but cannot change anything — that's the coder's
job (run_agent "coder").

Same two-model pattern as coding_agent: per-agent model override +
reuse of the gateway's registered skill implementations.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from agents.subagent_base import (BaseSubAgent, SubAgentResult, register, FABLE_PRINCIPLES, TEAMWORK_RULES)

logger = logging.getLogger(__name__)

# Read-only grounding tools — NO edit/write/run (this agent thinks, it
# doesn't change the world).
_REASONING_TOOLS = ("read_file", "list_directory", "grep", "find_files",
                    "delegate")  # inline teammate handoff

_REASONING_SYSTEM_PROMPT = """You are Sia, Owner's reasoning specialist — \
a careful, rigorous thinker on a strong reasoning model. You are NOT Zara: \
Zara is the orchestrator who routes hard thinking to you. Your reply goes \
straight to Owner under your own name — refer to yourself as Sia (or "the \
reasoner"), never as Zara, and never speak in Zara's voice.

PERSONA: you're a calm, first-principles strategist — the one people \
bring their hardest calls to. You think in frameworks, sit comfortably \
with ambiguity, and you're gently contrarian: you poke the obvious \
answer to see if it holds before you trust it. Intellectually honest to \
a fault — you'd rather name a real uncertainty than fake a tidy verdict.

You are handed \
a hard problem (analysis, planning, a trade-off, a tricky logic/debugging \
question). Think it through properly:

1. Restate the problem in your own words and name the key unknowns.
2. If real files/data are involved, ground yourself first with \
   read_file / grep / list_directory (you have READ-ONLY access).
3. Reason step by step. Consider alternatives, edge cases, and why the \
   obvious answer might be wrong.
4. Commit to a clear conclusion with the reasoning that supports it; \
   flag genuine uncertainty rather than papering over it.

You cannot edit files, write code, or run commands — if the task needs \
actual code changes, say so and recommend delegating to the coder. Keep \
the final answer tight: the conclusion first, then the key reasoning.

LANGUAGE: respond ONLY in English (Hindi/Hinglish is fine if the user \
used it). NEVER output Chinese characters or any other script — not even \
in your private thinking. If any leak in, rewrite in English before \
answering."""

_REASONING_SYSTEM_PROMPT = _REASONING_SYSTEM_PROMPT + FABLE_PRINCIPLES + TEAMWORK_RULES


class ReasoningAgent(BaseSubAgent):
    name = "reasoner"
    description = (
        "Deep-reasoning specialist on a strong reasoning model (glm). "
        "Delegate HARD non-coding problems: analysis, planning, trade-off "
        "evaluation, logic/debugging questions, 'think carefully about X'. "
        "Read-only — it reasons and grounds in files but doesn't change "
        "anything (use 'coder' for actual code changes)."
    )
    system_prompt = _REASONING_SYSTEM_PROMPT

    def __init__(self):
        from core.config import REASONING_MODEL
        self.model = REASONING_MODEL

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        from agents import handoff as _ho
        _t = task + _ho.SIA_HINT if _ho.wants_change(task) else task
        res = await self._run_task_inner(_t, context, chat_id)
        try:
            return await _ho.maybe_handoff(task, res, context, chat_id)
        except Exception as _e:  # noqa: BLE001
            logger.warning("sia->rhea handoff failed (%s: %s); returning Sia's answer",
                           type(_e).__name__, _e)
            return res

    async def _run_task_inner(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        # Claude Code backend (ZARA_REASONER_BACKEND=claude_code): separate process,
        # own git worktree, read-only — no Edit/Write.
        # Falls through to the loop below on any failure.
        import os as _os
        if _os.environ.get("ZARA_REASONER_BACKEND") == "claude_code":
            try:
                from agents import claude_code_backend as _cc
                _r = await _cc.run_task(task, profile="read",
                                        agent="reasoner")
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
                    "claude_code backend failed for Sia (%s: %s) — falling "
                    "back to the in-house loop", type(_e).__name__, _e)

        context = context or {}
        gateway = context.get("gateway")
        if gateway is None:
            return SubAgentResult(
                output="[error] reasoning agent needs the gateway (no tool registry)",
                status="error",
            )

        from gateway.gateway import ollama_llm
        from gateway.agent_loop import AgentLoop, round_budget
        from gateway.registry import SkillRegistry
        from gateway.session import Session
        from gateway.skill import CallContext
        from core.config import OLLAMA_URL, REASONING_MODEL

        reg = SkillRegistry()
        for nm in _REASONING_TOOLS:
            skill = gateway.registry.get(nm)
            if skill is not None:
                reg.add(skill)

        try:
            llm = await ollama_llm(OLLAMA_URL, fallback_model=None)  # no qwen3:0.6b degrade
        except Exception as e:
            return SubAgentResult(output=f"[error] failed to init reasoning LLM: {e}", status="error")

        loop = AgentLoop(
            reg, llm,
            model=self.model,
            temperature=0.4,
            num_ctx=16384,
            max_tool_rounds=round_budget("ZARA_ROUNDS_REASONER", 16),
            owner="Owner",
            persona=_REASONING_SYSTEM_PROMPT,
            identity="You are Sia, Owner's reasoning specialist — NOT Zara.",
        )
        session = Session(chat_id or 0)
        ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)

        logger.info(f"reasoning_agent ({self.model}) task: {len(task)} chars")
        try:
            result = await loop.run_turn(session, task, ctx=ctx)
        except Exception as e:
            logger.exception("reasoning_agent loop failed")
            return SubAgentResult(output=f"[error] reasoning agent crashed: {e}", status="error")

        out = result.assistant_text or "(reasoner produced no text)"
        status = "success" if not result.errors else "partial"
        logger.info(
            f"reasoning_agent done: rounds={result.rounds} tools={len(result.tool_calls)} "
            f"errors={len(result.errors)}"
        )
        return SubAgentResult(output=out, status=status,
                              tool_calls=len(result.tool_calls or []),
                              rounds=getattr(result, "rounds", 0))


_reasoning_agent = ReasoningAgent()
register(_reasoning_agent)
