"""
gateway — the top-level orchestrator for Zara's agent capabilities.

Public API:
    Gateway             — the orchestrator (lifecycle + handle_user_message)
    GatewayConfig       — dataclass with model/temp/etc.
    Skill, SkillRegistry, Session, CallContext
    AgentLoop, LLMRequest, LLMResponse, TurnResult
    MutationLog, MutationRecord, apply_text_change, apply_full_write
    ollama_llm          — factory for the production LLM client

The Gateway is a thin seam between the existing main.py and the new
agent loop.  The existing live bot keeps running; once Stage 1d
refactors main.py, the bot just constructs a Gateway and hands
incoming Telegram messages to `handle_user_message`.
"""

from .skill import Skill, CallContext
from .registry import SkillRegistry
from .session import Session, BufferedTurn
from .mutation import (
    MutationLog, MutationRecord,
    apply_text_change, apply_full_write, dry_run_python,
)
from .agent_loop import (
    AgentLoop, LLMRequest, LLMResponse, LLMCallable,
    TurnResult, make_mock_llm,
)
from .gateway import Gateway, GatewayConfig, ollama_llm

__all__ = [
    "Skill", "CallContext",
    "SkillRegistry",
    "Session", "BufferedTurn",
    "MutationLog", "MutationRecord",
    "apply_text_change", "apply_full_write", "dry_run_python",
    "AgentLoop", "LLMRequest", "LLMResponse", "LLMCallable",
    "TurnResult", "make_mock_llm",
    "Gateway", "GatewayConfig", "ollama_llm",
]
