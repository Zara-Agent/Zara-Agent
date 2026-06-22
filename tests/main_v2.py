"""
main_v2.py — Stage 1d: gateway-integrated entry point.

Strategy: do everything the old main.py does (preserving all side
effects, registered tools, sub-agents, background loops, etc.), then
ADD a parallel event handler that routes plain text through the new
gateway and replies with the gateway's output in a separate message.

This is intentionally additive. The old agent.py path is untouched.
If v2 misbehaves, kill the v2 process and v1 (the old main.py) is
still running unchanged.

After we verify v2 produces good output, stage 1d-step2 will swap the
old path for the gateway path entirely.

Side-by-side mode:
  - User sends: "hi"
  - Old agent replies (as before)
  - Gateway also replies (in a separate message, prefixed "[v2]")

Use /v2 <text> to skip the old path and only get the gateway reply.
"""

import asyncio
import logging
import subprocess
import threading
import sys
from pathlib import Path

# Ensure local imports resolve the same way as the old main.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from telethon import TelegramClient, events
from telethon.sessions import StringSession

# ── Preserve every import side effect the old main.py had ────────────────────
# Sub-agents register themselves on import
import legacy.agent as agent_mod
import agents.german_tutor as german_tutor_mod
import proactive as proactive_mod
import agents.subagent_base as subagent_mod
import agents.filesystem_agent as filesystem_agent
import agents.job_agent as job_agent
import agents.job_applier_agent as job_applier_agent
import agents.gmail_agent as gmail_agent
import agents.researcher_agent as researcher_agent

from core.config import (
    ALLOWED_CHAT_IDS, DATA_DIR, GENE_POOL_PATH, GERMAN_TIP_HOUR,
    LOCK_FILE, MODEL, OLLAMA_GENERATE_URL, OLLAMA_URL,
    PROACTIVE_ENABLED, PROACTIVE_MAX_HOURS, PROACTIVE_MIN_HOURS,
    TELETHON_API_HASH, TELETHON_API_ID, TELETHON_SESSION,
)
from handlers import register_handlers
from legacy.memory import ConversationMemory
from proactive import ChannelMonitor, ProactiveMessenger
from agents.german_tutor import GermanTutor
from core.security import SingleInstance
from utils.stickers import StickerCache
from webhook import start_webhook

# v2 is the primary responder: silence the old path's catch-all text handler
import os as _os
_os.environ["ZARA_GATEWAY_PRIMARY"] = "1"

# ── New: the gateway ─────────────────────────────────────────────────────────
from gateway import (
    Gateway, GatewayConfig, ollama_llm, Skill, SkillRegistry,
)
from legacy.memory import ConversationMemory as _Memory
from tools.parse_tg_tool_schema import extract_schema_from_description
from core.system_prompt import build_system_prompt as _build_v1_persona

logger = logging.getLogger(__name__)


# ── logging (same as main.py) ────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(Path(DATA_DIR) / "agent_v2.log"),
        logging.StreamHandler(),
    ],
)


def _check_ollama():
    import requests
    try:
        r = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL in models:
            print(f"✅ Model: {MODEL}")
        else:
            print(f"⚠️  Model '{MODEL}' not found. Available: {models}")
    except Exception as e:
        print(f"⚠️  Ollama: {e}")


def _start_tunnel():
    """Start the cloudflared tunnel.  Idempotent: kills any existing
    'cloudflared tunnel run agent' processes first so we don't
    accumulate dozens of duplicates on bot restarts.
    """
    try:
        import shutil, subprocess as _sp
        if not shutil.which("cloudflared"):
            print("⚠️  cloudflared not found — webhook only on local network")
            return
        # Kill any existing tunnel processes for THIS tunnel name
        try:
            _sp.run(["pkill", "-9", "-f", "cloudflared tunnel run agent"],
                    check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
        except Exception:
            pass
        # Brief grace period so the port is released
        import time as _t; _t.sleep(0.5)
        _sp.Popen(
            ["cloudflared", "tunnel", "run", "agent"],
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        print("🌐 Cloudflare tunnel started")
    except Exception as e:
        logger.error(f"Tunnel start error: {e}")


# ── Build the gateway ───────────────────────────────────────────────────────
async def _build_gateway(client: TelegramClient) -> Gateway:
    """Construct a Gateway.  Wires the LLM client (Ollama), the existing
    memory store, and registers each tool from agent._TG_REGISTRY as a
    Skill so the gateway can call them."""
    cfg = GatewayConfig(
        model=MODEL,
        temperature=0.7,
        num_ctx=8192,
        max_tool_rounds=6,
        owner="Owner",
        # Per-chat persona: v1's full system prompt (mode overlay,
        # sam/owner branching, voice tone tag, DeepMind upgrade,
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


def _register_tg_registry_as_skills(gw: Gateway):
    """Promote every entry in agent._TG_REGISTRY to a gateway Skill.

    The legacy registry stores its parameter spec as a free-text
    'params: ...' line in the description.  We parse that into JSON
    Schema with parse_tg_tool_schema.  The callable signature is
    `fn(params: dict, _fn: Callable | None = None) -> Awaitable[result]`.
    We wrap it to the gateway's `(args, ctx) -> result` signature.
    """
    count = 0
    long_tail = 0
    for tool_name, meta in agent_mod._TG_REGISTRY.items():
        try:
            desc = meta.get("description", tool_name) or tool_name
            schema = extract_schema_from_description(desc)
            fn = meta.get("fn")
            if fn is None:
                continue
            def make_skill_fn(_fn, _name):
                async def skill_fn(args, *, ctx):
                    args = dict(args or {})
                    # Safety: messaging tools must target the current chat.
                    # Override whatever the LLM hallucinated so files/messages
                    # never leak to a different conversation.
                    if _name.startswith("send_") and ctx is not None and ctx.chat_id is not None:
                        args["target"] = str(ctx.chat_id)
                    return await _fn(args)
                skill_fn.__name__ = f"tg_{_name}"
                return skill_fn
            # Strip the "params: ..." trailer from the description for the model
            import re as _re
            clean_desc = _re.sub(r"\n*\s*params?\s*:.*$", "", desc, flags=_re.DOTALL).strip()
            if not clean_desc:
                clean_desc = tool_name
            # Promote critical messaging/file/web tools to always-on so the
            # LLM can use them in a single turn without search_tools().
            always_on = tool_name in {
                "send_message", "send_file", "send_photo", "send_location",
                "send_poll", "send_album", "send_contact", "send_reaction",
                "forward_messages", "download_media", "get_messages",
                "get_dialogs", "search_messages", "mark_as_read",
                "create_and_send_file", "edit_message", "delete_messages",
                "get_me", "get_user_info", "resolve_entity",
                "web_fetch", "web_search", "find_files",
            }
            skill = Skill(
                name=tool_name,
                description=clean_desc,
                parameters=schema,
                fn=make_skill_fn(fn, tool_name),
                required=schema.get("required", []),
                category="telegram",
                always_on=always_on,
                tags=["telegram", "user-account"],
            )
            gw.registry.add(skill)
            count += 1
            if always_on:
                logger.debug(f"promoted {tool_name} to always-on")
            else:
                long_tail += 1
        except Exception as e:
            logger.warning(f"could not wrap tg tool {tool_name!r}: {e}")
    logger.info(f"promoted {count} telegram tools to long-tail skills")


# ── main coroutine ──────────────────────────────────────────────────────────
async def run():
    # ── connect Telethon (identical to main.py) ─────────────────────────────
    from telethon.network import ConnectionTcpAbridged

    client_kwargs = dict(
        api_id=TELETHON_API_ID,
        api_hash=TELETHON_API_HASH,
        connection_retries=5,
        retry_delay=10,
        timeout=30,
        connection=ConnectionTcpAbridged,
    )

    client = TelegramClient(StringSession(TELETHON_SESSION), **client_kwargs)
    await client.connect()
    if not await client.is_user_authorized():
        logger.warning("Session expired — would need re-auth (skipping in v2)")
        return
    logger.info("✅ Telethon connected (v2)")

    # Populate entity cache
    try:
        await client.get_dialogs(limit=50)
    except Exception as e:
        logger.warning(f"dialog fetch: {e}")

    for chat_id in ALLOWED_CHAT_IDS:
        try:
            await client.get_entity(chat_id)
            logger.info(f"resolved {chat_id}")
        except Exception as e:
            logger.warning(f"could not resolve {chat_id}: {e}")

    # ── inject client into modules (same as main.py) ───────────────────────
    agent_mod.telethon_client = client
    proactive_mod.telethon_client = client
    german_tutor_mod.telethon_client = client
    subagent_mod.telethon_client = client

    # ── register telegram tools + tool engine (same as main.py) ────────────
    try:
        from tools.telegram_tools import register_telegram_tools
        register_telegram_tools(client, agent_mod._TG_REGISTRY)
        logger.info(f"telegram_tools registered ({len(agent_mod._TG_REGISTRY)} tools)")
    except Exception as e:
        logger.warning(f"telegram_tools: {e}")

    try:
        from tools.tool_engine import register_tool_engine
        register_tool_engine(
            client, agent_mod._TG_REGISTRY,
            ollama_url=OLLAMA_GENERATE_URL, model=MODEL,
        )
        logger.info(f"tool_engine registered ({len(agent_mod._TG_REGISTRY)} total)")
    except Exception as e:
        logger.warning(f"tool_engine: {e}")

    # ── build the gateway ──────────────────────────────────────────────────
    gw, gw_memory, gw_memory_store, gw_bootstrap_store, gw_write_gates = await _build_gateway(client)
    _register_tg_registry_as_skills(gw)
    logger.info(
        f"gateway ready: {len(gw.registry)} skills "
        f"({len(gw.registry.always_on())} always-on, "
        f"{len(gw.registry.long_tail())} long-tail)"
    )

    # ── shared state (same as main.py) ─────────────────────────────────────
    app_state = {"telethon_client": client, "ubuntu_ip": None}
    sticker_cache = StickerCache()
    agent_mod._sticker_cache = sticker_cache
    asyncio.create_task(sticker_cache.load(client))

    # ── background loops (same as main.py) ─────────────────────────────────
    memory = ConversationMemory()
    pm = ProactiveMessenger(memory)
    asyncio.create_task(pm.run())

    from proactive import SensoryAutonomyLoop
    asyncio.create_task(SensoryAutonomyLoop(memory).run())

    from proactive import NightlyJobApplier
    asyncio.create_task(NightlyJobApplier().run())

    from proactive import DreamingLoop
    asyncio.create_task(DreamingLoop(memory).run())

    from proactive import RoutineSchedulerLoop
    asyncio.create_task(RoutineSchedulerLoop(memory).run())

    channel_monitor = ChannelMonitor()

    # ── webhook + tunnel (same as main.py) ─────────────────────────────────
    asyncio.create_task(start_webhook(app_state))
    threading.Thread(target=_start_tunnel, daemon=True).start()

    # ── German tutor (same as main.py) ──────────────────────────────────────
    asyncio.create_task(GermanTutor().run())

    # ── register the OLD handlers (so /commands work) ──────────────────────
    # Pass the v2 memory store so the v1 path also writes to the same
    # .memory/ directory (Phase 13).
    register_handlers(client, channel_monitor, memory_store=gw_memory_store)

    # ── ADD: memory-layer TG handlers (/memory, /memory_recall) ──────────
    if gw_memory_store is not None:
        try:
            from memory_layer.handlers_memory import (
                register_memory_handlers, _set_meta_getter,
            )
            _set_meta_getter(lambda key: gw_memory._meta_get(0, key))
            n = register_memory_handlers(
                client, gw_memory_store, write_gates=gw_write_gates,
            )
            logger.info(f"memory handlers registered ({n} commands)")
        except Exception as e:
            logger.warning(f"memory handlers: {e}")

    # ── ADD: gateway-side handler ───────────────────────────────────────────
    # Strategy: for any text message, after the old handler runs (and
    # potentially replies), the gateway ALSO processes the message and
    # DMs the user with its own reply (prefixed "[v2]") so the user can
    # compare.

    import re as _re

    def _strip_reply_prefix(text: str) -> str:
        """Remove wire-protocol wrappers the LLM sometimes echoes back
        into its final reply.  These are INPUT-only constructs and
        should never appear in OUTPUT to the user.

        Strips:
          - [Replying to: '...']  (we inject this in _resolve_reply_context)
          - <tool_response ...> ... </tool_response>  (Hermes tool results)
          - <tool_call> {json} </tool_call>  (Hermes tool calls)
        """
        if not text:
            return text
        # Drop every <tool_response ...>...</tool_response> block,
        # including their contents (the model is supposed to consume
        # the result and speak; if it parrots the block, the user
        # doesn't want to see raw JSON).
        text = _re.sub(
            r"<tool_response\b[^>]*>.*?</tool_response>",
            "", text, flags=_re.DOTALL | _re.IGNORECASE,
        )
        # Drop every <tool_call>{...}</tool_call> block (same idea —
        # the user doesn't want raw tool-call JSON in the reply).
        text = _re.sub(
            r"<tool_call>\b.*?</tool_call>",
            "", text, flags=_re.DOTALL | _re.IGNORECASE,
        )
        # Strip the [Replying to: ...] prefix
        text = _re.sub(
            r"^\s*\[Replying to:[^\]]*\]\s*\n+",
            "", text, count=1, flags=_re.IGNORECASE,
        )
        # Collapse runs of 3+ blank lines that may have been left
        # behind after stripping, then lstrip.
        text = _re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    async def _with_thinking(event, coro, *, status_q=None):
        """Run `coro` while showing a thinking indicator and a read receipt.

        Flow (matches Telegram's "read → typing → reply" feel):
          1. Send read-receipt for the incoming message (blue double-check ✓)
          2. Send a 'thinking' status message and start a 1s-cycle spinner
          3. Send Telegram 'typing' chat action every 4s
          4. When `coro` returns, delete the spinner message and return
          5. On exception, edit the spinner to show the error
          6. If `status_q` is given, drain it on each tick and use the
             latest string as the spinner text.  This shows the user
             which tool just fired and what it returned — the agent
             loop pushes "running read_file..." / "read 4kb" strings
             into the queue as it goes.
        """
        stop = asyncio.Event()
        status_msg = None
        dots = ["", ".", "..", "..."]
        latest_status: list[str] = [""]
        if status_q is None:
            status_q = asyncio.Queue()

        # 1. Read receipt — show the blue double-check so the user
        #    knows the bot has actually picked up the message.
        try:
            await client.send_read_acknowledge(event.chat_id, event.message)
        except Exception:
            logger.debug("read ack failed (non-fatal)")

        async def _indicator():
            nonlocal status_msg
            i = 0
            try:
                status_msg = await event.respond(f"thinking{dots[0]}")
            except Exception:
                logger.warning("could not send initial thinking msg")
                status_msg = None
            last_text = ""
            while not stop.is_set():
                # Drain any new status strings the agent loop pushed.
                # We only keep the latest — multiple pushes within a
                # single tick collapse to one spinner update.
                try:
                    while True:
                        latest_status[0] = status_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                # Prefer the latest status string from the agent loop
                # (e.g. "reading CLAUDE.md...") over the default
                # "thinking..." dot animation.  When the queue goes
                # quiet we fall back to dots so the spinner never
                # looks frozen.
                text = latest_status[0] or f"thinking{dots[i % 4]}"
                try:
                    if status_msg is not None and text != last_text:
                        await status_msg.edit(text)
                        last_text = text
                    await client.action(event.chat_id, "typing")
                except Exception:
                    pass
                i += 1
                # 1s cadence so the dot spinner is visible.  Telegram's
                # typing action expires after ~5s, so we re-send every
                # 4 cycles (~4s) inside the loop.
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

        indicator_task = asyncio.create_task(_indicator())
        try:
            result = await coro
            stop.set()
            try:
                await asyncio.wait_for(indicator_task, timeout=1.0)
            except asyncio.TimeoutError:
                indicator_task.cancel()
            # Delete the spinner so the reply appears fresh (no leftover
            # "thinking..." sitting in the chat).  Reply is sent by the
            # caller *after* this returns.
            try:
                if status_msg is not None:
                    await status_msg.delete()
            except Exception:
                pass
            return result
        except Exception as e:
            stop.set()
            try:
                await asyncio.wait_for(indicator_task, timeout=1.0)
            except asyncio.TimeoutError:
                indicator_task.cancel()
            try:
                if status_msg is not None:
                    await status_msg.edit(f"[error] {type(e).__name__}: {e}")
            except Exception:
                pass
            raise

    async def _resolve_reply_context(event) -> tuple[str, str | None]:
        """If the incoming message is a reply to another message, return
        (text_to_process, replied_to_text).  Otherwise just
        (event.text, None).

        Uses event.get_reply_message() — the official telethon API.
        (event.message.reply_to is a METHOD, not a property; calling it
        as an attribute returns the bound method object, not the
        replied-to message.  Common gotcha.)
        """
        text = event.text or ""
        # event.is_reply is True iff event.message.reply_to_msg_id is set
        if not getattr(event, "is_reply", False):
            return text, None
        try:
            replied = await event.get_reply_message()
        except Exception as e:
            logger.warning(f"could not resolve reply-to: {e}")
            return text, None
        if not replied:
            return text, None
        try:
            replied_text = (replied.text or replied.raw_text or "").strip()
        except Exception:
            replied_text = ""
        if not replied_text and getattr(replied, "media", None):
            # Replied-to is media (photo/voice/etc) with no caption.
            replied_text = f"[{replied.media.__class__.__name__}]"
        if not replied_text:
            return text, None
        return (
            f"[Replying to: {replied_text!r}]\n\n{text}",
            replied_text,
        )

    @client.on(events.NewMessage(func=lambda e: (
        e.is_private
        and e.sender_id in ALLOWED_CHAT_IDS
        and e.text
        and not e.text.startswith("/")
        and not e.media       # v2 only handles text; media goes to v1 path
    )))
    async def gateway_side_path(event):
        """Side-by-side: run the gateway on this text and send its reply
        alongside the old agent's.  Only show the prefix if there were
        errors, so the user just sees the gateway's text in normal cases."""
        try:
            text, replied_to = await _resolve_reply_context(event)
            if replied_to:
                logger.info(
                    f"v2: routing text from chat {event.chat_id} "
                    f"(reply-to {replied_to[:60]!r}): {event.text[:60]}"
                )
            else:
                logger.info(f"v2: routing text from chat {event.chat_id}: {event.text[:60]}")

            # Per-turn status queue: the agent loop pushes tool events
            # into this; _with_thinking drains it and edits the spinner
            # so the user sees "reading CLAUDE.md..." / "read 4kb" /
            # "sending photo..." etc.  Each turn gets a fresh queue.
            status_q: asyncio.Queue = asyncio.Queue()

            async def _run():
                # Inject the status queue into the CallContext so the
                # agent loop can push to it.
                from gateway.skill import CallContext
                return await gw.handle_user_message(
                    event.chat_id, text, status_q=status_q,
                )

            result = await _with_thinking(event, _run(), status_q=status_q)
            # Strip the [Replying to: '...'] prefix that we injected
            # into the LLM input — the model sometimes echoes it
            # back.  It's noise in the final reply.
            reply = _strip_reply_prefix(result.assistant_text)
            if result.errors:
                reply = f"[v2 | errs={len(result.errors)} | rounds={result.rounds} tools={len(result.tool_calls)} dur={result.duration_ms}ms]\n\n{reply}"
            # If the memory layer held back this turn for PII approval,
            # surface the gate's message to the user (memory_layer
            # write_gate put it in session.system_extras).
            sess = gw.sessions.get(event.chat_id)
            pending_msg = (sess.system_extras.get("memory_pending_pii")
                           if sess is not None else None)
            if pending_msg:
                reply = f"{reply}\n\n{pending_msg}"
            # ---- anti-hallucination safety net ----
            # If any send_* tool failed in this turn but the LLM
            # claimed success, the user needs to know — even if the
            # model is confidently wrong.  We append a fenced, clearly
            # bracketed correction that the LLM cannot have written.
            failed_sends = [
                tc for tc in result.tool_calls
                if tc.get("status") == "error" and tc.get("name", "").startswith("send_")
            ]
            if failed_sends:
                names = ", ".join(tc["name"] for tc in failed_sends)
                corrections = []
                for tc in failed_sends:
                    err = tc.get("error", "(unknown error)")
                    if len(err) > 200:
                        err = err[:200] + "..."
                    corrections.append(f"{tc['name']}: {err}")
                correction_block = (
                    "\n\n---\n"
                    f"⚠️ **Heads up — {len(failed_sends)} tool(s) failed in this turn "
                    f"({names}).** The model may have claimed success above, "
                    f"but they actually did not happen. Real reason:\n"
                    + "\n".join(f"  • {c}" for c in corrections)
                )
                reply = reply + correction_block
            # Truncate if very long
            if len(reply) > 3500:
                reply = reply[:3500] + f"\n\n[truncated, full length {len(result.assistant_text):,}]"
            await event.respond(reply)
            logger.info(f"v2: replied (text len={len(result.assistant_text)}, errors={len(result.errors)})")
        except Exception as e:
            logger.exception(f"v2 handler failed: {e}")
            try:
                await event.respond(f"[v2 | ERROR] {type(e).__name__}: {e}")
            except Exception:
                pass

    @client.on(events.NewMessage(pattern=r"/v2 (.+)", func=lambda e: e.is_private))
    async def gateway_only(event):
        """Use only the gateway path (skip the old agent)."""
        try:
            text = event.pattern_match.group(1)
            logger.info(f"v2: exclusive gateway call: {text[:60]}")

            async def _run():
                return await gw.handle_user_message(event.chat_id, text)

            result = await _with_thinking(event, _run())
            reply = _strip_reply_prefix(result.assistant_text)
            if result.errors:
                reply = f"[v2 | errs={len(result.errors)} | {result.duration_ms}ms]\n\n{reply}"
            if len(reply) > 3500:
                reply = reply[:3500] + "\n\n[truncated]"
            await event.respond(reply)
        except Exception as e:
            logger.exception(f"v2 exclusive: {e}")
            await event.respond(f"[v2 | ERROR] {type(e).__name__}: {e}")

    @client.on(events.NewMessage(func=lambda e: (
        e.is_private
        and e.sender_id in ALLOWED_CHAT_IDS
        and e.media
        and getattr(e.media, "document", None)
        and getattr(e.media.document, "mime_type", "").startswith("audio/ogg")
    )))
    async def gateway_voice_path(event):
        """Handle incoming voice notes: download → transcribe → gateway → optional voice reply."""
        try:
            from utils.voice_handler import download_voice_note, transcribe_voice, send_voice_reply

            async with event.client.action(event.chat_id, "record-audio"):
                path = await download_voice_note(event)
                if path is None:
                    await event.respond("[voice] couldn't download your voice note.")
                    return
                text = transcribe_voice(path)
                path.unlink(missing_ok=True)

            if not text:
                await event.respond("[voice] couldn't understand that. try again or send text.")
                return

            logger.info(f"v2 voice: transcribed '{text[:60]}...' from chat {event.chat_id}")

            result = await gw.handle_user_message(event.chat_id, text)
            reply = _strip_reply_prefix(result.assistant_text)
            if result.errors:
                reply = f"[v2 | errs={len(result.errors)} | {result.duration_ms}ms]\n\n{reply}"

            # If VOICE_REPLY is enabled, send voice note; otherwise text
            if VOICE_REPLY:
                voice_ok = await send_voice_reply(event, reply)
                if not voice_ok:
                    await event.respond(reply)
            else:
                await event.respond(reply)

            logger.info(f"v2 voice: replied (len={len(result.assistant_text)}, errors={len(result.errors)})")
        except Exception as e:
            logger.exception(f"v2 voice handler failed: {e}")
            try:
                await event.respond(f"[v2 voice | ERROR] {type(e).__name__}: {e}")
            except Exception:
                pass

    @client.on(events.NewMessage(pattern=r"/v2status", func=lambda e: e.is_private))
    async def gateway_status(event):
        try:
            skills = gw.registry.summary()
            await event.respond(
                f"[v2 status]\n"
                f"skills: {len(gw.registry)} "
                f"({len(gw.registry.always_on())} always-on, {len(gw.registry.long_tail())} long-tail)\n"
                f"categories: {sorted({s.category for s in gw.registry.all()})}\n"
                f"sessions: {len(gw.sessions)}\n"
                f"model: {gw.config.model}\n\n"
                f"{skills}"
            )
        except Exception as e:
            await event.respond(f"[v2 | ERROR] {e}")

    # ── startup summary ─────────────────────────────────────────────────────
    print("╔════════════════════════════════════════════════════════════╗")
    print("║              ZARA v2 — gateway-integrated                  ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print(f"║  Old path: ACTIVE (unchanged)                              ║")
    print(f"║  New path: SIDECAR (gateway replies prefixed [v2])        ║")
    print(f"║  Skills:   {len(gw.registry):3d} total "
          f"({len(gw.registry.always_on())} always-on)                          ║")
    print(f"║  Model:    {gw.config.model:30s}       ║")
    print("║                                                            ║")
    print("║  Use /v2 <text>  to skip the old path and only get v2     ║")
    print("║  Use /v2status   to see the gateway's registry            ║")
    print("╚════════════════════════════════════════════════════════════╝")

    await client.run_until_disconnected()


def main():
    print("🤖 Self-Modifying Android Agent Starting (v2 — gateway sidecar)...")
    _check_ollama()
    asyncio.run(run())


if __name__ == "__main__":
    with SingleInstance(LOCK_FILE):
        main()
