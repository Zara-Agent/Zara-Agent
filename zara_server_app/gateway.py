"""The lazily built v2 Gateway used by PWA chat (one per process)."""

from pathlib import Path
from zara_server_app.config import logger


# ── lazy gateway singleton (v2 path) ──────────────────────────────────────────
# The PWA chat used to instantiate core.android_agent.AndroidAgent per request.
# That path is deprecated; we route through the v2 Gateway instead.
_gw = None

def _get_gateway():
    global _gw
    if _gw is None:
        from gateway.gateway import Gateway
        _gw = Gateway.from_config()
    return _gw


_agents_loaded = False


def _load_subagents():
    """Import the sub-agent modules so they self-register into
    subagent_base._AGENT_REGISTRY. main_v2 imports these at startup; the
    PWA process must do it too or '@rhea/@sia/…' returns 'agent not found'."""
    global _agents_loaded
    if _agents_loaded:
        return
    for mod in ("agents.coding_agent", "agents.reasoning_agent",
                "agents.researcher_agent", "agents.ml_intern_agent",
                "agents.hiring_agent"):
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"could not import {mod} for PWA agents: {e}")
    _agents_loaded = True


async def _build_pwa_gateway():
    """Build a FULLY memory-wired Gateway for the PWA — the SAME Zara the
    Telegram bot runs: persona (build_system_prompt), per-day markdown
    memory + semantic recall, bootstrap memory (who Owner is), and the
    write-gate. Without this the PWA was a blank-slate bot with no history
    or persona. Mirrors main_v2._build_gateway, minus the Telegram-only
    tools (which need a live TelegramClient and don't apply to the web).
    All memory pieces are None-safe."""
    from gateway.gateway import Gateway, GatewayConfig
    from gateway.agent_loop import round_budget
    from gateway.gateway import ollama_llm
    from core.config import MODEL, OLLAMA_URL, DATA_DIR as _DD
    from core.system_prompt import build_system_prompt

    cfg = GatewayConfig(
        # 2026-07-30: bumped 16384 -> 65536, same fix as main_v2.py.
        model=MODEL, temperature=0.7, num_ctx=65536,
        # 6 was the live cap everywhere; the loop's own default
        # (8) was never reached. She ran out mid-run_agent on
        # 2026-08-18 and reported budget exhaustion instead of
        # delegating. Env-tunable now — see round_budget().
        max_tool_rounds=round_budget("ZARA_MAX_TOOL_ROUNDS", 12),
        owner="Owner", persona=build_system_prompt,
        data_dir=Path(_DD), ollama_url=OLLAMA_URL,
    )
    llm = await ollama_llm(cfg.ollama_url)

    memory = None
    try:
        from core.conversation_memory import ConversationMemory
        memory = ConversationMemory()
    except Exception as e:
        logger.warning(f"PWA: ConversationMemory unavailable: {e}")

    memory_store = None
    bootstrap_store = None
    write_gates: dict = {}
    try:
        from memory_layer.store import Store
        memory_store = Store()
        try:
            from memory_layer.semantic import SemanticIndex
            memory_store.semantic = SemanticIndex(
                memory_store.base_dir, ollama_url=OLLAMA_URL)
            memory_store.on_append = memory_store.semantic.embed_turn_bg
        except Exception as e:
            logger.warning(f"PWA: semantic index unavailable: {e}")
    except Exception as e:
        logger.warning(f"PWA: memory store unavailable: {e}")
    try:
        from memory_layer.bootstrap import BootstrapStore
        bootstrap_store = BootstrapStore()
    except Exception as e:
        logger.warning(f"PWA: bootstrap store unavailable: {e}")

    gw = Gateway(cfg, llm, memory=memory, memory_store=memory_store,
                 bootstrap_store=bootstrap_store, write_gates=write_gates)
    try:
        from gateway.gateway import register_web_skills
        register_web_skills(gw)
    except Exception as e:
        logger.warning(f"PWA: register_web_skills failed: {e}")
    return gw


async def _ensure_gateway():
    """Build the memory-wired PWA Gateway once (inside the running loop —
    the sync _get_gateway's run_until_complete throws 'event loop is already
    running' mid-request). Falls back to the bare async factory if the full
    build fails, so chat still works."""
    global _gw
    if _gw is None:
        try:
            _gw = await _build_pwa_gateway()
            logger.info("PWA: full memory-wired gateway built")
        except Exception as e:
            logger.warning(f"PWA: full gateway build failed ({e}); using bare gateway")
            from gateway.gateway import Gateway
            _gw = await Gateway.from_config_async()
    _load_subagents()
    return _gw
