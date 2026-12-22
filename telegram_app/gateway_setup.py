"""Builds the v2 Gateway used by the Telegram bot."""

import os as _os
from core.conversation_memory import ConversationMemory
from core.config import DATA_DIR, MODEL, OLLAMA_URL
from gateway import Gateway, GatewayConfig, ollama_llm
from pathlib import Path
from telethon import TelegramClient
from core.system_prompt import build_system_prompt as _build_v1_persona
from telegram_app.log import logger
from gateway.agent_loop import round_budget


# ── Build the gateway ───────────────────────────────────────────────────────
async def _build_gateway(client: TelegramClient) -> Gateway:
    """Construct a Gateway.  Wires the LLM client (Ollama), the existing
    memory store, and registers each tool from agent._TG_REGISTRY as a
    Skill so the gateway can call them."""
    cfg = GatewayConfig(
        model=MODEL,
        temperature=0.7,
        # 2026-07-30: the system prompt alone (all tool/skill descriptions
        # inline, Hermes-style) now runs 74k-87k chars (~21k-25k tokens).
        # At 16384 this left NO room for conversation history -- trim was
        # dropping 33-35 messages on every single turn, so Zara had zero
        # real memory even within one exchange. Bumped with real headroom.
        num_ctx=65536,
        # 6 was the live cap in all three entrypoints; the loop's
        # own default (8) was never reached. She ran out mid-
        # run_agent on 2026-08-18 ("my full 6 tool rounds") and
        # reported exhaustion instead of delegating. Env-tunable
        # now — see gateway.agent_loop.round_budget.
        max_tool_rounds=round_budget("ZARA_MAX_TOOL_ROUNDS", 12),
        owner="Owner",
        # Per-chat persona: v1's full system prompt (mode overlay,
        # guest/owner branching, voice tone tag, DeepMind upgrade,
        # ECC rules, German tutor, conciseness rules). Callable is
        # invoked with chat_id for every turn.
        persona=_build_v1_persona,
        data_dir=Path(DATA_DIR),
        # Keep the full ollama URL (including /api/chat) — the
        # recall ranker and the gateway's ollama_llm() both accept
        # either a base URL or a full /api/chat URL. Stripping
        # /api/chat here would break ollama_llm() (it appends
        # /api/chat on its own). See plan Phase 6 self-decision.
        ollama_url=OLLAMA_URL,
    )
    llm = await ollama_llm(cfg.ollama_url)
    memory = ConversationMemory()

    # Memory layer: open the per-day markdown store + per-chat write
    # gate. The store is shared across the whole process; the write
    # gates are per-chat. Both are None-safe — if construction
    # fails (e.g. read-only fs), the gateway still works without
    # long-form memory.
    memory_store = None
    bootstrap_store = None
    write_gates: dict[int, object] = {}
    try:
        from memory_layer.store import Store
        from memory_layer.write_gate import WriteGate
        memory_store = Store()  # uses cwd() / .memory
        logger.info(f"memory store opened at {memory_store.base_dir}")
    except Exception as e:
        logger.warning(f"memory store unavailable: {e}")

    # Semantic memory: embedding index (nomic-embed-text via local ollama).
    # New turns embed at write time (daemon thread); recall fuses cosine
    # hits in (see memory_layer.fusion).
    #
    # This was default-OFF from the note "running a LOCAL embed model on the
    # Pi CPU is too slow (137M model took minutes to load)". Re-measured on
    # 2026-08-18 against the real 12.6k-vector index, that diagnosis blamed
    # the wrong half:
    #
    #     embed (nomic-embed-text, warm) ....... 68 ms
    #     cosine scan (pure-python dot loop) ... 866 ms   <-- the actual cost
    #
    # The scan is a matmul; numpy does it in ~5 ms (211x, bit-identical).
    # End-to-end search() is now 101-121 ms against a 600 ms budget, so the
    # gate defaults ON. ZARA_SEMANTIC_MEMORY=0 still turns it off.
    #
    # The "minutes to load" part was real but separate: nomic-embed-text had
    # been evicted from Ollama (nothing embedded between 2026-07-29 and
    # 2026-08-18) and every turn paid a cold pull that silently failed.
    if memory_store is not None and \
            _os.environ.get("ZARA_SEMANTIC_MEMORY", "1") == "1":
        try:
            from memory_layer.semantic import SemanticIndex
            memory_store.semantic = SemanticIndex(
                memory_store.base_dir, ollama_url=OLLAMA_URL)
            memory_store.on_append = memory_store.semantic.embed_turn_bg
            logger.info(
                f"semantic index ready ({memory_store.semantic.count()} vectors)")
        except Exception as e:
            logger.warning(f"semantic index unavailable: {e}")
    else:
        logger.info("semantic memory disabled (keyword recall only)")

    # MAG layer 4 (structured facts) -> the recall block. The layer existed
    # and was written to, but recall never READ it: nothing outside the
    # recall_facts tool ever surfaced a fact, so a stored "location:
    # City" only reached the model if she thought to go asking.
    # Duck-typed onto the store the same way .semantic is.
    if memory_store is not None:
        def _facts_provider(query, limit, chat_id, _mem=memory):
            rows = _mem.get_facts_ranked(chat_id, query or "", limit) or []
            return [(r.get("key"), r.get("value")) for r in rows
                    if isinstance(r, dict)]
        memory_store.facts_provider = _facts_provider
        logger.info("facts provider attached to recall")

    try:
        from memory_layer.bootstrap import BootstrapStore
        bootstrap_store = BootstrapStore()
        logger.info(f"bootstrap store opened at {bootstrap_store._base}")
    except Exception as e:
        logger.warning(f"bootstrap store unavailable: {e}")

    gw = Gateway(
        cfg, llm,
        memory=memory,
        memory_store=memory_store,
        bootstrap_store=bootstrap_store,
        write_gates=write_gates,
    )
    return gw, memory, memory_store, bootstrap_store, write_gates
