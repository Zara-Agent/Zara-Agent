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

import re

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
import agents.coding_agent as coding_agent  # registers the "coder" sub-agent
import agents.reasoning_agent as reasoning_agent  # registers the "reasoner" sub-agent
import agents.ml_intern_agent as ml_intern_agent  # registers the "ml_intern" sub-agent
import agents.hiring_agent as hiring_agent  # registers the "recruiter" sub-agent

from core.config import (
    ALLOWED_CHAT_IDS, ALLOWED_GROUP_IDS, GROUP_CHATS_ENABLED,
    DATA_DIR, GENE_POOL_PATH, GERMAN_TIP_HOUR,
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
from gateway.agent_loop import round_budget
_os.environ["ZARA_GATEWAY_PRIMARY"] = "1"

# Stage 4d: when ZARA_CRON_PRIMARY=1 the unified cron Runner drives the
# 7 background jobs (proactive, sensory, nightly applier, dreaming,
# routine scheduler, german tutor, memory_idle) via gw.start_cron().
# When 0 (default for now — safe rollout) the legacy proactive.py loops
# run instead, exactly as before.  Flip to 1 to cut over; flip back to
# 0 to back out.  The two MUST NOT both run or jobs fire twice.
ZARA_CRON_PRIMARY = _os.environ.get("ZARA_CRON_PRIMARY", "0") == "1"

# ── New: the gateway ─────────────────────────────────────────────────────────
from gateway import (
    Gateway, GatewayConfig, ollama_llm, Skill, SkillRegistry,
)
from gateway.skill import CallContext   # gateway slash commands build one
from legacy.memory import ConversationMemory as _Memory
from tools.parse_tg_tool_schema import extract_schema_from_description
from core.system_prompt import build_system_prompt as _build_v1_persona

logger = logging.getLogger(__name__)
# ── reply-context cleanup: strip tool-output blocks ──────────────────
# When the user replies to a bot message that contained an appended tool
# error (legacy agent used to tack "⚙️ **send_reaction** Output: ```...```"
# onto its outgoing text), the LLM saw the error string as if the user
# had said it, and parrotted the same canned response back.  This helper
# drops those blocks so the LLM only sees real user text.
_REPLY_TOOL_OUTPUT_RE = re.compile(
    r"\u26ed\ufe0f\s+\*\*[^*]+\*\*\s+Output:\s*\n```[^\n]*\n.*?```",
    flags=re.DOTALL,
)
_REPLY_TOOL_INLINE_RE = re.compile(
    r"\n\n\*\*[^*]+\*\*:\s+[^\n]+(?=\n|$)",
    flags=re.MULTILINE,
)


def _strip_tool_blocks(text):
    if not text:
        return text
    out = _REPLY_TOOL_OUTPUT_RE.sub("", text)
    out = _REPLY_TOOL_INLINE_RE.sub("", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out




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
    tunnel processes first so we don't accumulate duplicates on restart.

    Runs the **zara** tunnel (example.com → :8090 PWA,
    example.com → :8080 webhook per ~/.cloudflared/config.yml).
    The old 'agent' tunnel was deleted upstream; we also reap any stray
    'agent' runners so they stop returning 530.
    """
    try:
        import shutil, subprocess as _sp
        if not shutil.which("cloudflared"):
            print("⚠️  cloudflared not found — webhook only on local network")
            return
        # Reap any existing tunnel runners (the new zara AND the dead agent).
        for pat in ("cloudflared tunnel run zara", "cloudflared tunnel run agent"):
            try:
                _sp.run(["pkill", "-9", "-f", pat],
                        check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            except Exception:
                pass
        # Brief grace period so the port is released
        import time as _t; _t.sleep(0.5)
        _sp.Popen(
            ["cloudflared", "tunnel", "run", "zara"],
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        print("🌐 Cloudflare tunnel started (zara)")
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


# Tools that deliver to a chat via a `target` param but whose name does
# NOT contain "send" — these must also be pinned to the current chat.
_CHAT_TARGET_TOOLS = {
    "create_and_send_file", "upload_file", "reply_to_message",
}

# Read-side tools where a missing/hallucinated `target` should DEFAULT to
# the current chat (not be forced — cross-chat reads are legitimate).
# "download the file I sent" / "check the last messages" must not die on
# entity-resolution because the model guessed a username.
_CHAT_DEFAULT_TOOLS = {
    "download_media", "get_messages", "search_messages", "mark_as_read",
}

# Placeholder targets the model invents instead of a real peer. These used to
# be passed through verbatim to _resolve(), which looks a non-numeric target up
# as a Telegram USERNAME -- so download_media(target="chat") died with
# 'No user has "chat" as username' and Owner's resume PDF was never read
# (2026-08-06 12:51). Filling the target only when it was MISSING wasn't
# enough: a wrong target is just as useless as no target, and on these
# read-side tools the current chat is the only sane meaning.
#
# Deliberately excluded: "me" and "self", which Telethon already resolves to
# Saved Messages -- those are real destinations, not placeholders.
_PLACEHOLDER_TARGETS = {
    "chat", "this chat", "this_chat", "thischat", "the chat",
    "current", "current chat", "current_chat", "currentchat",
    "here", "this", "this conversation", "conversation",
}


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
            # send_reaction: was dropped because the small model looped
            # (guessing target/message_id, retrying invalid emojis, NOT_MODIFIED).
            # Safe to re-enable now - the wrapper below auto-fills target +
            # message_id from CallContext, and the tool short-circuits on
            # NOT_MODIFIED so retries can't burn tool rounds. 2026-07-24.
            desc = meta.get("description", tool_name) or tool_name
            schema = extract_schema_from_description(desc)
            fn = meta.get("fn")
            if fn is None:
                continue
            def make_skill_fn(_fn, _name):
                async def skill_fn(args, *, ctx):
                    args = dict(args or {})
                    # Safety: any tool that delivers to a chat must target
                    # the CURRENT chat.  Override whatever the LLM
                    # hallucinated so files/messages never leak to another
                    # conversation.  This must catch more than `send_*`:
                    # `create_and_send_file` was the live leak — it starts
                    # with `create_`, slipped the old `send_` check, and
                    # delivered to the LLM-chosen id (e.g. Sam's).
                    if ctx is not None and ctx.chat_id is not None and (
                        _name in _CHAT_TARGET_TOOLS or "send" in _name
                    ):
                        args["target"] = str(ctx.chat_id)
                    # send_reaction: also auto-fill message_id from the
                    # message we're responding to. Docstring promises it; now
                    # it actually happens.
                    if (_name == "send_reaction" and ctx is not None
                            and ctx.message_id is not None
                            and not args.get("message_id")):
                        args["message_id"] = int(ctx.message_id)
                    # Read-side default: current chat when the target is
                    # omitted OR is a placeholder the model made up.
                    if (ctx is not None and ctx.chat_id is not None
                            and _name in _CHAT_DEFAULT_TOOLS):
                        _t = args.get("target")
                        _bogus = (isinstance(_t, str)
                                  and _t.strip().lower() in _PLACEHOLDER_TARGETS)
                        if not _t or _bogus:
                            if _bogus:
                                logger.info(
                                    "%s: replacing placeholder target %r with "
                                    "chat %s", _name, _t, ctx.chat_id)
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
                "send_poll", "send_album", "send_contact",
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


# Reel-link flow state: chat_id -> {"path": downloaded clip, "ts": when}.
# A pasted reel link downloads + sends the clip + asks to confirm; a short
# "yes" within the window then triggers the frame-by-frame explanation.
_pending_reels: dict = {}
_REEL_PENDING_TTL = 600  # seconds


def _is_affirm(s: str) -> bool:
    import re as _re
    s = (s or "").strip().lower()
    if len(s) > 25:                       # confirmations are short
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    return bool(toks & {
        "yes", "yep", "yeah", "ya", "yup", "sure", "ok", "okay", "go",
        "explain", "do", "please", "haan", "ha", "han", "sahi", "dekh",
        "dekho", "bata", "batao", "kar", "karo", "y"}) or s in (
        "go ahead", "break it down", "go for it")


def _is_neg(s: str) -> bool:
    import re as _re
    s = (s or "").strip().lower()
    if len(s) > 25:
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    return bool(toks & {
        "no", "nope", "nah", "dont", "skip", "nahi", "mat", "cancel", "leave"})


def _is_save_intent(text: str) -> bool:
    """True if the text asks to SAVE/KEEP a media item (not analyze it).

    Hinglish + English. Only meaningful when a video/photo is present in
    context -- so "save this video" / "rakh do" / "keep it" save the clip
    instead of running vision on it. "save battery" / "save power" are
    filtered (not a media save). Called only from the video save branches.
    """
    import re as _re
    s = (text or "").strip().lower()
    if not s or len(s) > 200:
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    if toks & {"battery", "power", "energy"}:
        return False  # "save battery" -- not a media save
    if toks & {"save", "rakh", "store"}:
        return True
    if "keep" in toks and (toks & {"this", "it", "the", "video", "clip", "ye", "vo"}):
        return True
    return False


def _build_photo_prompt(desc: str, ocr: str, caption: str) -> str:
    """Turn what we saw in a photo into the text the gateway gets.

    `desc` is the VLM description, `ocr` the OCR.space text (either may be
    empty), `caption` whatever Owner typed with the image. The two readers
    answer different questions: the VLM describes the scene, OCR reads dense
    screenshot text far more reliably, so both are offered when present.
    """
    parts = []
    if desc:
        parts.append(f"What the photo shows:\n{desc}")
    if ocr:
        parts.append(f"Text read out of it by OCR:\n{ocr}")
    seen = "\n\n".join(parts)
    if caption:
        return (f"[Owner sent a photo. What it contains, for YOUR eyes only "
                f"-- do not read it back to him:\n{seen}\n]\n\n{caption}")
    # No caption = no question asked. The failure mode here is a bland
    # restatement of the obvious ("nice choice!"), or worse, repeating a
    # reaction already given to the same thing earlier in the chat.
    return (f"[Owner sent a photo with no caption. What it contains, for YOUR "
            f"eyes only -- do NOT read it back to him:\n{seen}\n]\n\n"
            f"React the way a friend would who just glanced at it: one or two "
            f"natural lines that engage with something SPECIFIC in it. Do NOT "
            f"narrate or list what it shows -- he sent it, he already knows. "
            f"Do NOT give a generic filler reaction. Read the conversation "
            f"above first: if you have already reacted to this same thing "
            f"earlier, do not say that again -- pick up a detail you have not "
            f"mentioned yet, or ask about one. If a tool would genuinely help "
            f"here (looking something up, saving it, tracking it), use it.")


def _photo_ocr(path) -> str:
    """OCR.space text for an image; '' on any failure. The v1 photo path fed
    this to the model and it is worth keeping -- screenshots are mostly text."""
    try:
        from utils import ocr_image_file
        out = (ocr_image_file(str(path)) or "").strip()
        return "" if out.startswith("Error:") else out
    except Exception as e:
        logger.warning(f"photo OCR failed: {e}")
        return ""


async def _meme_to_zara_drain(client):
    """Forward memes King shares into Zara's OWN chat as real images.

    King's rule (2026-10-04): "only memes goes to her". She runs on a Telethon
    user session, so nothing but this client can post as her - a Bot API token
    cannot (AGENT_TOKEN -> 401; TELEMETRY_BOT_TOKEN is a different bot, Mila).

    Hermes stages the file on the Pi and appends
    {"file": <path>, "cap": <caption>, "chat_id": <id>} to
    /home/user/.agent_data/meme_to_zara.jsonl; this loop forwards it with
    client.send_file and rewrites the file with only the records that failed, so
    a failed send is retried and a successful one is consumed. Same shape as
    _gh_alert_drain.
    """
    import json as _json
    from pathlib import Path as _P
    q = _P("/home/user/.agent_data/meme_to_zara.jsonl")
    while True:
        try:
            if q.exists() and q.stat().st_size > 0:
                lines = q.read_text(encoding="utf-8").splitlines()
                kept = []
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec = _json.loads(ln)
                    except Exception:
                        continue
                    path = rec.get("file") or ""
                    chat = int(rec.get("chat_id") or 123456789)
                    cap = rec.get("cap") or ""
                    try:
                        if not _P(path).exists():
                            logger.warning("meme_to_zara: missing file %s", path)
                            continue
                        await client.send_file(chat, path, caption=cap)
                        logger.info("meme_to_zara: sent %s to %s", path, chat)
                    except Exception as _e:
                        logger.warning("meme_to_zara send failed: %s", _e)
                        kept.append(ln)
                if kept:
                    q.write_text("\n".join(kept) + "\n", encoding="utf-8")
                else:
                    try:
                        q.unlink()
                    except Exception:
                        pass
        except Exception as _e:
            logger.warning("meme_to_zara tick error: %s", _e)
        await asyncio.sleep(15)


async def _heartbeat_loop():
    """Touch a heartbeat file every few minutes so the stack watchdog +
    the startup crash-recovery check can tell a real outage (stale file)
    from a quick manual restart (fresh file)."""
    import time as _t
    from pathlib import Path as _P
    hb = _P.home() / ".agent_data" / "bot_heartbeat"
    hb.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            hb.write_text(str(_t.time()), encoding="utf-8")
        except Exception:
            pass
        await asyncio.sleep(300)  # 5 min


async def _gh_alert_drain(client):
    """Drain GitHub-401 escalation records written by zara-discord.

    discord_bot.py appends to /home/user/.agent_data/gh_alerts.jsonl
    whenever a GitHub token fails 3+ times in an hour. This task reads
    each line, DMs Owner, and removes the consumed record. Cheap loop
    (every 15s); no work if the file is empty or missing.
    """
    import json as _json
    from pathlib import Path as _P
    p = _P("/home/user/.agent_data/gh_alerts.jsonl")
    while True:
        try:
            if p.exists() and p.stat().st_size > 0:
                # read all, then rewrite file with only unconsumed lines
                lines = p.read_text(encoding="utf-8").splitlines()
                kept: list[str] = []
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec = _json.loads(ln)
                    except Exception:
                        continue
                    msg = rec.get("msg")
                    if msg:
                        try:
                            await client.send_message(123456789, msg)
                        except Exception as _e:  # noqa: BLE001
                            logger.warning("gh alert dm failed: %s", _e)
                            kept.append(ln)  # retry next tick
                    # else drop the record (we already sent it)
                if kept:
                    p.write_text("\n".join(kept) + "\n", encoding="utf-8")
                else:
                    try:
                        p.unlink()
                    except Exception:
                        pass
        except Exception as _e:  # noqa: BLE001
            logger.warning("gh_alert_drain tick error: %s", _e)
        await asyncio.sleep(15)


# ── main coroutine ──────────────────────────────────────────────────────────
async def run():
    # ── connect Telethon (identical to main.py) ─────────────────────────────
    from telethon.network import ConnectionTcpAbridged

    client_kwargs = dict(
        api_id=TELETHON_API_ID,
        api_hash=TELETHON_API_HASH,
        connection_retries=0,
        retry_delay=10,
        timeout=30,
        connection=ConnectionTcpAbridged,
    )

    # MTProto proxy fallback: when ZARA_MTPROXY="server:port:secret" is set,
    # telethon dials Telegram THROUGH the proxy instead of directly — so the
    # bot reaches Telegram even when the ISP blocks it (the India ban),
    # without depending on a phone-wide VPN that leaks Termux/IPv6 traffic.
    # Off by default ("") → unchanged direct connection.
    from core.config import ZARA_MTPROXY
    if ZARA_MTPROXY.strip():
        try:
            from telethon.network import (
                ConnectionTcpMTProxyRandomizedIntermediate)
            server, port, secret = ZARA_MTPROXY.strip().split(":", 2)
            client_kwargs["connection"] = (
                ConnectionTcpMTProxyRandomizedIntermediate)
            client_kwargs["proxy"] = (server, int(port), secret)
            logger.info("Telethon: using MTProto proxy %s:%s", server, port)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Telethon: bad ZARA_MTPROXY %r (%s) — want 'server:port:secret'; "
                "falling back to direct connection", ZARA_MTPROXY, e)

    client = TelegramClient(StringSession(TELETHON_SESSION), **client_kwargs)
    # Connect with an OUTER retry loop that never gives up. Without this, when
    # Telegram is unreachable (e.g. the India ban) client.connect() exhausts
    # its retries and RAISES → run() exits → the process dies → the watchdog
    # relaunches it ~every 4 min, and each relaunch spawns another watchdog.
    # Staying alive and retrying quietly stops that crash-loop; when Telegram
    # (or an MTProxy) becomes reachable the connect simply succeeds.
    _conn_attempt = 0
    while True:
        try:
            await client.connect()
            break
        except Exception as e:  # noqa: BLE001
            _conn_attempt += 1
            logger.warning(
                "Telethon connect failed (attempt %d) — staying alive, retry "
                "in 60s (likely the Telegram block): %s", _conn_attempt, e)
            await asyncio.sleep(60)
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

    # ── crash-recovery notice (paired with the stack watchdog) ─────────────
    # The bot touches a heartbeat file every few minutes. On startup, if that
    # file is STALE (older than the threshold), the bot was down for real —
    # tell Owner so a phantom-kill / deep-sleep reap isn't silent. A quick
    # MANUAL restart leaves a fresh heartbeat, so this stays quiet then (no
    # flag race). Self-contained: see _heartbeat_loop below.
    try:
        import time as _t
        from pathlib import Path as _P
        _hb = _P.home() / ".agent_data" / "bot_heartbeat"
        _STALE = 12 * 60  # seconds; > heartbeat interval + a couple of misses
        if _hb.exists() and ALLOWED_CHAT_IDS:
            down_for = _t.time() - _hb.stat().st_mtime
            if down_for > _STALE:
                mins = int(down_for // 60)
                await client.send_message(
                    ALLOWED_CHAT_IDS[0],
                    f"⚙️ heads up — I was offline for ~{mins} min (phone "
                    f"reaped Termux, most likely) and the watchdog just "
                    f"brought me back. all good now.")
                logger.info(f"sent crash-recovery notice (down ~{mins}m)")
    except Exception as e:
        logger.warning(f"crash-recovery notice failed: {e}")

    # ── inject client into modules (same as main.py) ───────────────────────
    agent_mod.telethon_client = client
    proactive_mod.telethon_client = client
    german_tutor_mod.telethon_client = client
    subagent_mod.telethon_client = client
    # user-defined reminders (schedule_reminder skill) fire via the
    # cron user_reminders job, which sends through this client.
    import cron.reminders as _reminders_mod
    _reminders_mod.telethon_client = client
    # scheduled-AGENT tasks (schedule_agent_task skill) ride the same
    # user_reminders tick and deliver their agent's output via this client.
    # (gateway is injected below, next to cron_jobs._gateway.)
    import cron.scheduled_agents as _sched_agents_mod
    _sched_agents_mod.telethon_client = client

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
    # self_fix: she can propose a patch to her own code. Rhea writes it in an
    # isolated git worktree on its own branch and Owner reviews the diff --
    # deliberately NOT a live edit, because the component whose self-reports
    # are unreliable should not also be the one rewriting itself unattended.
    try:
        from gateway.self_fix import register_self_fix
        register_self_fix(gw.registry, gw)
    except Exception as _e:
        logger.warning("self_fix unavailable: %s", _e)
    # A real browser. She could already FETCH a page but not RENDER one, so
    # anything client-rendered came back as an empty shell she then reported
    # as the content. Registers nothing when no browser is installed.
    try:
        # Skill imported HERE: main_v2 only imports CallContext at module
        # level, so referencing Skill would NameError at runtime while still
        # compiling cleanly — the same trap as the round_budget scope bug.
        from gateway.skill import Skill as _Skill
        from tools.browser_tools import build_skills as _browser_skills
        _bs = _browser_skills(_Skill)
        for _sk in _bs:
            gw.registry.add(_sk)
        if _bs:
            logger.info("browser skills registered (%d)", len(_bs))
    except Exception as _e:  # noqa: BLE001
        logger.warning("browser skills unavailable: %s", _e)
    try:
        import code_graph
        code_graph.register(gw)
        logger.info("code graph skills registered")
    except Exception as _e:
        logger.warning(f"code graph skills unavailable: {_e}")
    logger.info(
        f"gateway ready: {len(gw.registry)} skills "
        f"({len(gw.registry.always_on())} always-on, "
        f"{len(gw.registry.long_tail())} long-tail)"
    )

    # ── shared state (same as main.py) ─────────────────────────────────────
    # `gateway` is what lets /agent/run drive a sub-agent in THIS process:
    # Myra/Sia need the live tool registry, and a second Gateway built in a
    # helper script competes with this one for the same cloud model.
    app_state = {"telethon_client": client, "ubuntu_ip": None, "gateway": gw}
    sticker_cache = StickerCache()
    agent_mod._sticker_cache = sticker_cache
    asyncio.create_task(sticker_cache.load(client))

    # liveness heartbeat (paired with the stack watchdog + recovery notice)
    asyncio.create_task(_heartbeat_loop())

    # Beats to zara-cloud, which alerts when they stop (no-op without its env).
    from tools.cloud_heartbeat import cloud_heartbeat_loop
    asyncio.create_task(cloud_heartbeat_loop(client, gw_memory_store))

    # 2026-07-24: drain GitHub 401-escalation alerts written by zara-discord
    # when a token fails 3+ times in an hour. Cheap 15s loop, no-op when
    # the file is empty.
    asyncio.create_task(_gh_alert_drain(client))
    asyncio.create_task(_meme_to_zara_drain(client))

    # One-time portfolio backfill so the analytics/graph aren't empty —
    # scans recent channel history (INSERT OR IGNORE, safe to repeat).
    from core.config import PORTFOLIO_CHANNEL_ID as _PF_CH
    if _PF_CH:
        async def _pf_backfill():
            try:
                from core.portfolio import backfill
                await backfill(client, _PF_CH, limit=800)
            except Exception:
                logger.exception("portfolio backfill task failed")
        asyncio.create_task(_pf_backfill())

    # ── background jobs ────────────────────────────────────────────────────
    memory = ConversationMemory()

    if ZARA_CRON_PRIMARY:
        # Stage 4d: the unified cron Runner drives all 7 jobs.  Bootstrap
        # the proactive singletons (the tick callables delegate to them),
        # then start the runner.  We do NOT spawn the legacy .run() loops
        # below — that would double-fire every job.
        import cron.jobs as cron_jobs
        cron_jobs.bootstrap(memory)
        cron_jobs._gateway = gw  # skill_health job needs the registry + coder
        _sched_agents_mod.gateway = gw  # scheduled-agent tasks run via gw
        await gw.start_cron()
        logger.info("cron: ZARA_CRON_PRIMARY=1 — unified runner drives all cron jobs")
    else:
        # Legacy path: each proactive class runs its own forever-loop.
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

        # Portfolio digest (weekly Monday 09:00) — not in the cron registry
        # when ZARA_CRON_PRIMARY=0, so run a small weekly checker here so
        # Owner still gets his graph + report digest on the legacy path.
        import datetime as _dt

        async def _pf_digest_legacy():
            import cron.jobs as _cron_jobs
            _cron_jobs.bootstrap(memory)
            _cron_jobs._gateway = gw
            while True:
                now = _dt.datetime.now()
                # Monday = 0 in Python weekday(); only the 09:00 window.
                if now.weekday() == 0 and now.hour == 9 and now.minute < 5:
                    try:
                        await _cron_jobs.tick_portfolio_digest()
                    except Exception:
                        logger.exception("portfolio digest legacy failed")
                    # Avoid re-firing all hour; next check after the window.
                    await asyncio.sleep(3600)
                else:
                    await asyncio.sleep(300)  # check every 5 min
        asyncio.create_task(_pf_digest_legacy())

        logger.info("cron: ZARA_CRON_PRIMARY=0 — legacy proactive loops active (+ portfolio digest)")

    channel_monitor = ChannelMonitor()

    # ── webhook + tunnel (same as main.py) ─────────────────────────────────
    asyncio.create_task(start_webhook(app_state))
    threading.Thread(target=_start_tunnel, daemon=True).start()

    # Preload the STT model off the event loop. Loading faster-whisper takes
    # ~2s warm (~32s the very first time, when the weights still have to be
    # downloaded); without this that lands on whichever voice note arrives
    # first after a restart.
    def _warm_stt():
        try:
            from utils.voice_handler import warm_stt
            warm_stt()
        except Exception as e:  # noqa: BLE001
            logger.warning("stt warmup failed: %s", e)

    threading.Thread(target=_warm_stt, daemon=True).start()

    # ── German tutor (same as main.py) ──────────────────────────────────────
    # When cron is primary, german_tutor is one of the 7 jobs the runner
    # drives (via cron.jobs.tick_german_tutor) — don't also run its loop.
    if not ZARA_CRON_PRIMARY:
        asyncio.create_task(GermanTutor().run())

    # ── register the OLD handlers (so /commands work) ──────────────────────
    # Pass the v2 memory store so the v1 path also writes to the same
    # .memory/ directory (Phase 13).
    register_handlers(client, channel_monitor, memory_store=gw_memory_store, gateway=gw)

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
        # Strip the reply-target phrasing if the LLM echoes it back in
        # its final reply. Match both the old [Replying to: ...] and
        # the new structured "The user is replying to this earlier
        # message: ... > ..." format we inject at the prompt layer.
        text = _re.sub(
            r"^\s*\[Replying to:[^\]]*\]\s*\n+",
            "", text, count=1, flags=_re.IGNORECASE,
        )
        text = _re.sub(
            r"^\s*The user is replying to this earlier message:.*?Their new message is:.*?(?=\Z|\n\n)",
            "", text, count=1, flags=_re.IGNORECASE | _re.DOTALL,
        )
        text = _re.sub(
            r"^\s*Owner is replying to .*?HIS NEW MESSAGE:.*?(?=\Z|\n\n)",
            "", text, count=1, flags=_re.IGNORECASE | _re.DOTALL,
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
        # The spinner used to edit once a SECOND for the whole turn (the dot
        # animation changes the text every tick), swallowing FloodWaitError
        # exactly like the streaming path did. ~60 edits/min on one message
        # is still well over Telegram's budget — turning streaming off alone
        # would only have slowed the flood from 4/s to 1/s. Cosmetic updates
        # get a longer default interval than the streamed answer did.
        from utils.edit_throttle import EditThrottle
        _spin_throttle = EditThrottle(
            float(_os.environ.get("ZARA_STATUS_EDIT_INTERVAL", "3.0")))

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
                if status_msg is not None and text != last_text:
                    if _spin_throttle.ready():
                        try:
                            await status_msg.edit(text)
                            _spin_throttle.mark_sent()
                            last_text = text
                        except Exception as _se:
                            _cd = _spin_throttle.handle(_se)
                            if _cd is not None:
                                logger.warning(
                                    "v2: telegram flood on spinner — backing "
                                    "off %.0fs", _cd)
                    else:
                        _spin_throttle.skip()
                # Chat actions are a separate, far more permissive quota than
                # message edits, so this stays on the 1s tick.
                try:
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

    async def _resolve_reply_context(event, status_q=None) -> tuple[str, str | None]:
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
        # 2026-11-08: Rhea posted two drafts he never picked. A LinkedIn post now
        # needs Owner's own "send/post" reply to that exact draft message.
        try:
            import re as _re2, json as _j2, time as _t2
            _m = _re2.search(r"LinkedIn draft ([0-9a-f]{8})", getattr(replied, "raw_text", "") or "")
            if _m and _re2.search(r"\b(send|post|publish|bhej\w*|daal\w*|kar de)\b", text, _re2.I):
                open("/home/user/storage/linkedin-factory/data/zara_approved.json", "w").write(
                    _j2.dumps({"draft": _m.group(1), "at": _t2.time()}))
                logger.info("linkedin: Owner approved draft %s by reply", _m.group(1))
        except Exception as _e:
            logger.warning("linkedin approval record failed: %s", _e)
        # If they replied to a VIDEO, analyze it (frames → vision) and feed
        # that in, so "what's happening in this?" on a reel works.
        try:
            _rdoc = getattr(getattr(replied, "media", None), "document", None)
            _is_rvid = bool(
                getattr(replied, "video", None) or getattr(replied, "gif", None)
                or (_rdoc and (getattr(_rdoc, "mime_type", "") or "").startswith("video/"))
            )
        except Exception:
            _is_rvid = False
        if _is_rvid:
            # 2026-08-08: SAVE intent on a replied-to video -> persist it,
            # don't vision+delete. He said "save this video", not "what's in it".
            if _is_save_intent(text):
                try:
                    import os as _os
                    _sd = _os.path.join(_os.path.expanduser("~"),
                                        "zara_downloads", "saved_clips")
                    _os.makedirs(_sd, exist_ok=True)
                    _vp = await replied.download_media(file=_sd)
                    if _vp:
                        return (f"[The user wants to SAVE the video clip they're "
                                f"replying to. It has been saved to {_vp}. Confirm "
                                f"briefly, in your natural voice, that it's saved "
                                f"and the filename "
                                f"({_os.path.basename(_vp)}).]\n\n{text}",
                                "[video: saved]")
                    logger.warning("reply-to-video save download failed; vision fallback")
                except Exception as e:
                    logger.warning(f"reply-to-video save failed: {e}")
            try:
                import tempfile, os as _os
                from tools.video_tools import analyze_local_video
                if status_q is not None:
                    status_q.put_nowait("watching the video…")
                async with event.client.action(event.chat_id, "record-video"):
                    _d = tempfile.mkdtemp(prefix="vreply_")
                    _vp = await replied.download_media(file=_d)
                    _analysis = await analyze_local_video(_vp) if _vp else "[error] couldn't download the video"
                    try:
                        _os.remove(_vp)
                    except Exception:
                        pass
                q = text or "What is in this video?"
                return (f"[The user is replying to a video clip. Frame-by-frame "
                        f"analysis of it:\n{_analysis}\n]\n\n{q}", "[video]")
            except Exception as e:
                logger.warning(f"reply-to-video analysis failed: {e}")
        # If they replied to a PHOTO, run it through vision and feed the
        # description in — so "inka bola" / "what's this?" on a photo works.
        try:
            _rdoc = getattr(getattr(replied, "media", None), "document", None)
            _rmime = (getattr(_rdoc, "mime_type", "") or "") if _rdoc else ""
            _is_rphoto = bool(getattr(replied, "photo", None)) or _rmime.startswith("image/")
        except Exception:
            _is_rphoto = False
        if _is_rphoto:
            try:
                import asyncio as _aio, tempfile, os as _os, shutil as _sh
                from tools.video_tools import describe_image
                if status_q is not None:
                    status_q.put_nowait("looking at the photo…")
                async with event.client.action(event.chat_id, "typing"):
                    _d = tempfile.mkdtemp(prefix="preply_")
                    _pp = await replied.download_media(file=_d)
                    _desc = ""
                    if _pp:
                        _girl = bool(getattr(
                            gw.session_for(event.chat_id), "girl_chat", False))
                        _desc = await _aio.to_thread(
                            describe_image, _pp,
                            "Describe this photo in detail: what's in it, any "
                            "visible text, brands, people, or context.")
                    _sh.rmtree(_d, ignore_errors=True)
                if _desc:
                    _cap = ""
                    try:
                        _cap = (replied.text or replied.raw_text or "").strip()
                    except Exception:
                        pass
                    _capline = f"Its caption was: {_cap!r}\n" if _cap else ""
                    q = text or "What is in this photo?"
                    return (f"[The user is replying to a photo they sent earlier. "
                            f"{_capline}What the photo shows:\n{_desc}\n]\n\n{q}",
                            "[photo]")
            except Exception as e:
                logger.warning(f"reply-to-photo analysis failed: {e}")
        # If they replied to a VOICE note / audio, transcribe it and feed
        # the text in — so "iska matlab?" / "a chat message" on a voice note
        # works, instead of the model trying (and failing) to download it.
        try:
            _rvdoc = getattr(getattr(replied, "media", None), "document", None)
            _rvmime = (getattr(_rvdoc, "mime_type", "") or "") if _rvdoc else ""
            _is_rvoice = bool(getattr(replied, "voice", None)) or _rvmime.startswith("audio/")
        except Exception:
            _is_rvoice = False
        if _is_rvoice:
            try:
                import asyncio as _aio, tempfile as _tf, shutil as _sh2
                from utils.voice_handler import transcribe_voice as _tv
                if status_q is not None:
                    status_q.put_nowait("listening to the voice note…")
                async with event.client.action(event.chat_id, "typing"):
                    _vd = _tf.mkdtemp(prefix="vreply_")
                    _vp = await replied.download_media(file=_vd)
                    _slang = getattr(gw.session_for(event.chat_id), "stt_lang", "hybrid")
                    _vtext = await _aio.to_thread(_tv, Path(_vp), _slang) if _vp else ""
                    _sh2.rmtree(_vd, ignore_errors=True)
                if _vtext:
                    _cap = ""
                    try:
                        _cap = (replied.text or replied.raw_text or "").strip()
                    except Exception:
                        pass
                    _capline = f"Its caption was: {_cap!r}\n" if _cap else ""
                    q = text or "What did I say in this voice note?"
                    return (f"[The user is replying to a voice note they sent "
                            f"earlier. {_capline}Transcript of it:\n{_vtext}\n]"
                            f"\n\n{q}", "[voice]")
            except Exception as e:
                logger.warning(f"reply-to-voice transcription failed: {e}")
        # Replied-to is a FILE (document that isn't a photo/video we already
        # handled above): tell the model exactly how to get it. Without
        # this the model only saw "[MessageMediaDocument]" — no filename,
        # no message id — and could neither download nor reference it.
        _rdoc2 = getattr(getattr(replied, "media", None), "document", None)
        if _rdoc2 is not None:
            fname = ""
            for _attr in getattr(_rdoc2, "attributes", []) or []:
                fname = getattr(_attr, "file_name", "") or fname
            mime = getattr(_rdoc2, "mime_type", "") or "unknown"
            size_kb = int(getattr(_rdoc2, "size", 0) or 0) // 1024
            cap = ""
            try:
                cap = _strip_tool_blocks(
                    (replied.text or replied.raw_text or "").strip()
                )
            except Exception:
                pass
            capline = f" Its caption was: {cap!r}." if cap else ""
            return (
                f"[The user is replying to a file they sent: "
                f"name={fname or 'unnamed'!r}, type={mime}, ~{size_kb}KB, "
                f"message_id={replied.id}.{capline} To use/read/analyze it, "
                f"call download_media with message_id={replied.id} — it saves "
                f"the file to disk and returns the path.]\n\n{text}",
                f"[file: {fname or mime}]",
            )
        try:
            replied_text = _strip_tool_blocks(
                (replied.text or replied.raw_text or "").strip()
            )
        except Exception:
            replied_text = ""
        if not replied_text and getattr(replied, "media", None):
            # Replied-to is media (photo/voice/etc) with no caption.
            replied_text = f"[{replied.media.__class__.__name__}]"
        if not replied_text:
            return text, None
        # Phrase the reply-target in a structured way so small models
        # (qwen3-4b-fast) can't miss it. The previous format used
        # repr() which 4B models often treat as a no-op string and
        # ignore. Plain quoted prose works better.
        # 2026-11-06: the quote used to be cut at 400 chars and followed by a
        # "re-derive it with a tool" order, so replying to one of her longer
        # messages (or a file/report) left her unable to read what he meant.
        # Keep the head AND tail of long quotes and say plainly whose message it is.
        _lim = 1800
        quoted = replied_text if len(replied_text) <= _lim else (
            replied_text[:_lim * 2 // 3] + "\n[...middle cut...]\n" + replied_text[-_lim // 3:])
        _who = ("YOUR OWN earlier message" if getattr(replied, "out", False)
                else "a message Owner sent earlier")
        return (
            f"Owner is replying to {_who}. Read it: it is what 'this', 'that' and "
            f"'it' in his new message refer to.\n\n"
            f"QUOTED MESSAGE:\n  > " + quoted.replace("\n", "\n  > ") + "\n\n"
            f"HIS NEW MESSAGE:\n  > {text}\n\n"
            f"Use the quoted message to understand him. Only if it states checkable "
            f"facts (file listings, command output, numbers) re-verify THOSE with a "
            f"tool before repeating them.",
            replied_text,
        )

    #: Slash words the GATEWAY owns, mapped to (skill, args). handlers.py
    #: owns /start /status /checkup /evolution; anything else starting with
    #: "/" used to fall through both paths and do nothing — "/task" was
    #: silently ignored (reported 2026-08-05).
    #:
    #: These are dispatched DIRECTLY to the skill rather than being fed to the
    #: model as text: a slash command should be deterministic. Routing "/task"
    #: through the LLM and hoping it picks set_mode is exactly the kind of
    #: maybe-it-fires behaviour a command is supposed to avoid.
    _GATEWAY_SLASH = {
        "task":  ("set_mode", {"mode": "task"}),
        "chat":  ("set_mode", {"mode": "chat"}),
        "auto":  ("set_mode", {"mode": "auto"}),
        "mode":  ("set_mode", {"mode": "auto"}),
    }

    def _should_handle(e) -> bool:
        """True if the v2 gateway should respond to this text message.

        - DMs: from an allowed sender.
        - Groups (when GROUP_CHATS_ENABLED): only when Zara is @mentioned
          or her message is replied to (Telethon sets e.mentioned for
          both), and the group is allowed (empty allowlist = any group).
        This keeps her from replying to every group message.
        """
        # A pasted link gets a webpage PREVIEW (MessageMediaWebPage) — that's
        # not real attached media, the message is still text (the reel flow
        # needs to see it). Only real media (photo/video/doc) is handled by
        # its own path, so skip those here.
        _real_media = bool(e.media) and type(e.media).__name__ != "MessageMediaWebPage"
        if not e.text or _real_media:
            return False
        # Slash text is normally a v1 command (handlers.py owns /start,
        # /status, /checkup, /evolution) so the gateway stays out of its way.
        # But a slash word that is NOT a registered command used to fall
        # through BOTH paths and do nothing at all — "/task" was silently
        # ignored (reported 2026-08-05). Gateway-owned slash words are let
        # through here and mapped to their skill below.
        if e.text.startswith("/"):
            _word = e.text[1:].split()[0].lower() if e.text[1:].split() else ""
            if _word not in _GATEWAY_SLASH and _word not in ("fast", "zara", "zoya", "myra", "sia", "nova", "rhea", "all", "group"):  # gateway toggles
                return False
        if e.is_private:
            return e.sender_id in ALLOWED_CHAT_IDS
        if not GROUP_CHATS_ENABLED:
            return False
        if not getattr(e, "mentioned", False):
            return False
        if ALLOWED_GROUP_IDS and e.chat_id not in ALLOWED_GROUP_IDS:
            return False
        return True

    # ── Portfolio analytics: silent capture of the portfolio channel ──
    # Every visit/inquiry message in PORTFOLIO_CHANNEL_ID is parsed and
    # stored for analytics. No reply, no ping — pure capture. _should_handle
    # already ignores this channel, so the gateway won't respond there.
    from core.config import PORTFOLIO_CHANNEL_ID
    if PORTFOLIO_CHANNEL_ID:
        @client.on(events.NewMessage(chats=PORTFOLIO_CHANNEL_ID))
        async def _portfolio_capture(event):
            try:
                from core.portfolio import get_store
                kind = get_store().record_message(
                    event.raw_text or "", tg_id=event.id)
                if kind:
                    logger.info("portfolio: captured %s (msg %s)", kind, event.id)
            except Exception:
                logger.exception("portfolio capture failed")

    # ── Reaction learning: capture Owner's reactions silently ─────────
    # When Owner reacts to a message, that's a preference signal. Record
    # it (no reply, no action) so it can shape future replies — "learn and
    # use later". Uses raw UpdateMessageReactions (user-account path).
    @client.on(events.Raw)
    async def _reaction_capture(update):
        try:
            if type(update).__name__ != "UpdateMessageReactions":
                return
            logger.info("reaction update: %s", repr(update)[:400])  # DIAG
            reactions = getattr(update, "reactions", None)
            peer = getattr(update, "peer", None)
            peer_uid = getattr(peer, "user_id", None)
            emoji = None
            # Primary: recent_reactions names the reactor.
            for rr in getattr(reactions, "recent_reactions", None) or []:
                uid = getattr(getattr(rr, "peer_id", None), "user_id", None)
                emo = getattr(getattr(rr, "reaction", None), "emoticon", None)
                logger.info("  recent: uid=%s emoji=%s", uid, emo)
                if uid in ALLOWED_CHAT_IDS and emo:
                    emoji = emo
                    break
            # Fallback: in a 1:1 DM with Owner, recent_reactions can be
            # absent — take the emoticon from results (it's his, the
            # account doesn't react to its own messages).
            if not emoji and peer_uid in ALLOWED_CHAT_IDS:
                for res in getattr(reactions, "results", None) or []:
                    emo = getattr(getattr(res, "reaction", None), "emoticon", None)
                    if emo:
                        emoji = emo
                        break
            if not emoji:
                return
            text = ""
            try:
                m = await client.get_messages(peer, ids=update.msg_id)
                text = getattr(m, "raw_text", "") or getattr(m, "message", "") or ""
            except Exception:
                pass
            from core.reactions import record_reaction
            record_reaction(emoji, text)
        except Exception:
            logger.exception("reaction capture failed")

    async def _handle_reel_link(event, url):
        """Download a pasted reel/short, send the clip back, and ask to
        confirm before explaining (download → confirm → explain)."""
        import tempfile, shutil as _sh, time as _t
        from utils.reel_dl import download_reel
        # Drop any earlier un-confirmed reel for this chat so its temp dir
        # doesn't leak when a new link replaces it.
        _prev = _pending_reels.pop(event.chat_id, None)
        if _prev:
            _cleanup_reel(_prev)
        async with event.client.action(event.chat_id, "record-video"):
            d = tempfile.mkdtemp(prefix="reel_")
            path, note = await asyncio.to_thread(download_reel, url, d)
        if not path:
            _sh.rmtree(d, ignore_errors=True)  # empty dir, nothing downloaded
            await event.respond(f"couldn't grab that clip 😕 — {note}")
            return
        try:
            await event.client.send_file(
                event.chat_id, path, caption="here's the clip 🎥")
        except Exception as e:
            logger.warning(f"reel send-back failed: {e}")
        _pending_reels[event.chat_id] = {"path": path, "dir": d, "ts": _t.time()}
        await event.respond("want me to break down what's in it? (yes / no)")

    def _cleanup_reel(pend: dict) -> None:
        """Remove a pending reel's whole temp dir (download + scratch)."""
        import shutil as _sh, os as _os
        d = pend.get("dir")
        if d:
            _sh.rmtree(d, ignore_errors=True)
        else:  # legacy entries without a dir — at least drop the file
            try:
                _os.remove(pend.get("path", ""))
            except Exception:
                pass

    async def _explain_reel(event, pend):
        """Frame-analyse a downloaded reel and explain it (Zara's voice)."""
        from tools.video_tools import analyze_local_video
        path = pend["path"]
        async with event.client.action(event.chat_id, "record-video"):
            try:
                analysis = await analyze_local_video(path)
            except Exception as e:
                await event.respond(f"couldn't analyse that clip: {e}")
                return
            finally:
                _cleanup_reel(pend)
        prompt = (f"[The user sent a video reel. A frame-by-frame visual "
                  f"analysis of it:\n{analysis}\n]\n\nExplain what's happening "
                  f"in this reel — what it's about, the key moments, and "
                  f"anything notable.")
        result = await gw.handle_user_message(
            event.chat_id, prompt, suppress_delegation=True)
        await _respond_media(event, _strip_reply_prefix(result.assistant_text),
                           "[sent a reel]")

    def _record_solo(event, reply, user_text=None):
        """persona chat with one girl (or Zara): keep the turn in HER notes."""
        try:
            from core import group_chat as _rgn
            _sn = gw.session_for(event.chat_id)
            if not getattr(_sn, "girl_chat", False) or _rgn.is_group(_sn):
                return
            _g = _rgn.solo_girl(_sn) or "zara"
            _rgn.record_turn(
                user_text or getattr(event, "raw_text", "") or event.text or "",
                [(_g, reply)])
        except Exception:
            pass

    async def _respond_media(event, reply, user_text=None):
        """Send a reply to a photo/video/voice/reel: one message per girl in
        group chat, otherwise one message (noted for the girl who said it)."""
        if not (reply or "").strip():
            reply = "❤️"
        if await _send_group_reply(event, reply, user_text):
            return
        _record_solo(event, reply, user_text)
        await event.respond(reply)

    async def _send_group_reply(event, reply, user_text=None):
        """2026-11-09 (Owner): group chat (/all) -> each girl's line goes
        out as its own Telegram message, with a short typing pause between
        them, instead of one block. Returns False when this is not a group
        reply, so the caller sends it the normal way."""
        try:
            from core import group_chat as _rg
            if not _rg.is_group(gw.session_for(event.chat_id)):
                return False
            parts = _rg.split_group_reply(reply)
        except Exception as e:
            logger.debug("group split skipped: %s", e)
            return False
        if len(parts) < 2:
            return False
        try:
            _rg.record_turn(user_text or getattr(event, "raw_text", "") or event.text or "", parts)
        except Exception:
            pass
        for i, (who, body) in enumerate(parts):
            if i:
                try:
                    async with client.action(event.chat_id, "typing"):
                        await asyncio.sleep(0.9)
                except Exception:
                    await asyncio.sleep(0.9)
            await event.respond(f"**{who.title()}:** {body}")
        logger.info("v2: group reply sent as %d messages", len(parts))
        return True

    def _build_reply(result, event):
        """Post-process a TurnResult into the final reply string, or
        None to suppress (double-send duplicate / empty-with-action). Shared
        by the _with_thinking path and _streamed_reply so the failure-ack,
        PII, memory-retraction, double-send, empty-reply and truncation
        rules cannot drift between the two send paths."""
        reply = _strip_reply_prefix(result.assistant_text)
        # ---- Gates A + B: inline receipt-diff (anti-hallucination) ----
        # Stop Zara shipping a verifiable claim she did not back with a
        # tool result THIS turn (the "154 skills" / "31 degrees" / "I sent
        # it" with no tool failure mode). Deterministic: no LLM judges the
        # LLM. Unsupported claims get redacted to [?] + a bracketed warning
        # (same idiom as the failed-sends block below). Self-claim rows are
        # written to the receipts ledger for audit/honesty-eval; the cron
        # closer skips kind="self" so they are flagged, not re-dispatched.
        try:
            import os as _os_g
            if _os_g.environ.get("ZARA_RECEIPT_GATE", "1") != "0":
                from core import receipt_gates as _rg
                _u_text = (getattr(event, "raw_text", "")
                           or getattr(event, "text", "") or "")
                _strip = _os_g.environ.get("ZARA_RECEIPT_STRIP", "1") != "0"
                reply, _recs = _rg.apply_inline_gate(
                    _u_text, reply, result.tool_calls, strip=_strip)
                if _recs:
                    try:
                        from core import receipts as _rcp
                        for _r in _recs:
                            _rcp.insert_claim(
                                chat_id=event.chat_id, kind="self",
                                subagent=None, task_text=_r["text"],
                                evidence=_r["evidence"])
                    except Exception as _le:
                        logger.debug("Gate B ledger write skipped: %s", _le)
        except Exception as _e:
            logger.debug("inline receipt gate skipped: %s", _e)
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
        # 2026-07-28: was `.startswith("send_")`, so a failed download,
        # write_file or run_terminal_command was never contradicted and
        # Zara's "done!" stood unchallenged. Now covers every failed tool.
        failed_sends = [
            tc for tc in result.tool_calls
            if tc.get("status") == "error"
        ]
        # ...but ONLY when she hasn't already owned the failure herself.
        # This net exists to catch a FALSE success claim. When the reply
        # already says it didn't work — "a chat message" — appending "the model may have claimed
        # success above" repeats the bad news in raw plumbing AND accuses
        # her of lying when she was straight with him (seen 2026-08-05,
        # manga_download). Same rule agent_loop._enforce_failure_honesty
        # already uses, and the same regex, so the two cannot drift.
        if failed_sends:
            try:
                from gateway.agent_loop import AgentLoop as _AL
                if _AL._FAILURE_ACK.search(reply or ""):
                    logger.info(
                        "tool failure already acknowledged in the reply — "
                        "skipping the correction block (%s)",
                        ", ".join(tc["name"] for tc in failed_sends))
                    failed_sends = []
            except Exception as _e:
                logger.debug("failure-ack check skipped: %s", _e)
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
                f"⚠️ **Heads up — {len(failed_sends)} tool(s) failed "
                f"({names}).** That didn't happen. Why:\n"
                + "\n".join(f"  • {c}" for c in corrections)
            )
            reply = reply + correction_block

        # ---- memory retraction notice ----
        # A fact was removed because Owner contradicted it. Say so out
        # loud: a memory that silently rewrites itself is harder to trust
        # than one that never forgets, and the whole failure this fixes
        # was Zara *claiming* to have corrected herself while the fact sat
        # untouched in her prompt (2026-08-07 a hobby).
        _corr = getattr(gw, "_last_memory_correction", None)
        if _corr:
            _gone = _corr.get("retracted", "").lstrip("- ").rstrip(".")
            reply = reply + (
                f"\n\n---\n🧠 removed from my memory: _{_gone}_ — "
                f"won't say that again.")
            gw._last_memory_correction = None
        # ---- double-send guard ----
        # The model sometimes calls send_message("...") to answer the
        # current chat AND returns the same text as its final reply —
        # the user gets the message twice.  If a successful
        # send_message this turn already delivered (roughly) this
        # text, don't send it again.  Corrections/PII notices above
        # still go out (reply != the bare duplicate by then).
        def _norm_txt(s: str) -> str:
            return " ".join((s or "").lower().split())
        already_sent = {
            _norm_txt(str((tc.get("args") or {}).get("text")
                          or (tc.get("args") or {}).get("message") or ""))
            for tc in result.tool_calls
            if tc.get("name") == "send_message" and tc.get("status") == "ok"
        }
        already_sent.discard("")
        nr = _norm_txt(reply)
        _has_extras = bool(failed_sends) or bool(pending_msg)
        if (not _has_extras) and nr and any(
                nr == s or nr in s or s in nr for s in already_sent):
            logger.info("v2: suppressed duplicate reply (already sent via send_message)")
            return None
        # ---- empty-reply guard ----
        # When Zara REACTS (or sends a sticker/file) instead of texting,
        # there's no reply text — sending "" raises ValueError. If the
        # turn produced any visible action (a reaction, a send_*), just
        # stay silent; only flag truly-empty turns with nothing at all.
        if not reply.strip():
            did_something = any(
                tc.get("status") == "ok" and (
                    tc.get("name", "").startswith("send_")
                    or tc.get("name") == "react_to_message")
                for tc in result.tool_calls
            )
            if did_something:
                logger.info("v2: no text reply (reaction/send only) — staying silent")
                return None
            reply = "👍"  # genuinely nothing happened — minimal ack
        # Truncate if very long
        if len(reply) > 3500:
            reply = reply[:3500] + f"\n\n[truncated, full length {len(result.assistant_text):,}]"
        return reply

    async def _streamed_reply(event, run_coro, mode, status_q=None):
        """Edit-in-place streaming reply (roadmap §1.3).

        `run_coro` is the coroutine FACTORY `_run` (called as
        `run_coro(on_token=...)`). mode='full' streams round-1 tokens into
        the sent message; mode='indicator' sends a static '…' and only
        finalizes. The on_token(None) sentinel (fired by run_turn when
        round 1 emits tool calls, or by the cloud->local fallback) switches
        the message to a working indicator; status_q tool-progress strings
        then own the message until the turn completes. Telegram edit limits
        are handled by debouncing token edits >=250ms and swallowing edit
        errors; >3900-char finals split via gateway._chunk_text."""
        from gateway.gateway import _chunk_text
        try:
            await client.send_read_acknowledge(event.chat_id, event.message)
        except Exception:
            logger.debug("read ack failed (non-fatal)")
        sent = await event.respond("…")
        logger.info(f"v2: streaming reply (mode={mode}) for chat {event.chat_id}")
        buf = {"s": ""}
        phase = {"tools": False}
        latest = [""]
        last = {"t": 0.0, "text": "…"}
        stop = asyncio.Event()
        # Paces edits and backs off on FloodWait. The old code edited every
        # 250ms and swallowed the flood error, so each further edit extended
        # the ban (271s/210s/142s/129s/98s on 2026-08-18). See
        # utils/edit_throttle.py.
        from utils.edit_throttle import EditThrottle
        throttle = EditThrottle(
            float(_os.environ.get("ZARA_STREAM_EDIT_INTERVAL", "1.5")))

        async def _edit(text, *, force=False):
            """Edit the streamed message. Returns True if it landed.

            Intermediate frames are DROPPED when we are pacing or cooling,
            never queued: each edit supersedes the last, so a skipped frame
            costs nothing and queuing them is what deepened the ban.
            """
            if not force and not throttle.ready():
                throttle.skip()
                return False
            try:
                await sent.edit(text[:3900])
                throttle.mark_sent()
                last["text"] = text
                return True
            except Exception as _e:
                cooldown = throttle.handle(_e)
                if cooldown is not None:
                    logger.warning(
                        "v2: telegram flood on edit — backing off %.0fs "
                        "(%d so far, %d frames dropped)",
                        cooldown, throttle.floods, throttle.skipped)
                return False  # missing msg / not-modified — non-fatal

        async def on_token(chunk):
            if mode != "full":
                return
            if chunk is None:
                phase["tools"] = True
                await _edit("⚙ working…")
                return
            if phase["tools"]:
                return  # later rounds buffer; no tokens expected
            buf["s"] += chunk
            if buf["s"] != last["text"]:
                await _edit(buf["s"])

        async def _drain():
            while not stop.is_set():
                if status_q is not None:
                    try:
                        while True:
                            st = status_q.get_nowait()
                            if st:
                                latest[0] = st
                    except asyncio.QueueEmpty:
                        pass
                    # Show tool progress when NOT actively streaming tokens
                    # (reply-context phase + tools phase). During the
                    # round-1 token stream on_token owns the message.
                    if latest[0] and (not buf["s"] or phase["tools"]) \
                            and latest[0] != last["text"]:
                        await _edit(f"⚙ {latest[0]}")
                try:
                    await client.action(event.chat_id, "typing")
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

        drain_task = asyncio.create_task(_drain())
        try:
            result = await run_coro(on_token=on_token)
            stop.set()
            try:
                await asyncio.wait_for(drain_task, timeout=1.0)
            except asyncio.TimeoutError:
                drain_task.cancel()
        except Exception as e:
            stop.set()
            try:
                await sent.edit(f"[error] {type(e).__name__}: {e}")
            except Exception:
                pass
            raise

        reply = _build_reply(result, event)
        if reply is None:
            try:
                await sent.delete()
            except Exception:
                pass
            logger.info(f"v2: streamed reply suppressed (mode={mode}) — double-send/empty")
            return result
        # group chat: swap the streamed block for one message per girl.
        try:
            from core import group_chat as _rgs
            _grp = (_rgs.is_group(gw.session_for(event.chat_id))
                    and len(_rgs.split_group_reply(reply)) > 1)
        except Exception:
            _grp = False
        if _grp:
            try:
                await sent.delete()
            except Exception:
                pass
            await _send_group_reply(event, reply)
            return result
        _record_solo(event, reply)
        if len(reply) <= 3900:
            if reply == last["text"]:
                # Streaming already put exactly this text on screen. Editing
                # a message to identical content raises MessageNotModified,
                # which used to fall through to delete+resend and made the
                # reply visibly blink out and come back.
                logger.debug("v2: final text already on screen — no edit needed")
            else:
                # Wait out any cooldown the stream earned before the one
                # edit that actually matters.
                _wait = throttle.sleep_for_final()
                if _wait > 0:
                    logger.info("v2: waiting %.0fs for telegram cooldown "
                                "before the final edit", _wait)
                    await asyncio.sleep(_wait)
                try:
                    await sent.edit(reply)
                except Exception as _e:
                    if "not modified" in str(_e).lower():
                        pass  # already correct on screen; nothing to do
                    elif throttle.handle(_e) is not None:
                        # FLOOD. Do NOT delete+resend: that spends two more
                        # calls on an already-penalised chat, and on
                        # 2026-08-18 both failed AFTER the placeholder was
                        # deleted, so the answer was lost outright and Zara
                        # reported it as sent. One bounded retry instead —
                        # the message is already on screen either way.
                        _w = throttle.sleep_for_final()
                        logger.warning(
                            "v2: flood on final edit — retrying once in %.0fs",
                            _w)
                        await asyncio.sleep(_w)
                        try:
                            await sent.edit(reply)
                        except Exception as _e2:
                            logger.error(
                                "v2: final edit still failing after backoff "
                                "(%s: %s) — leaving streamed text in place",
                                type(_e2).__name__, _e2)
                    else:
                        logger.warning(
                            "v2: final edit failed (%s: %s) — falling back to "
                            "delete+resend", type(_e).__name__, _e)
                        try:
                            await sent.delete()
                        except Exception:
                            pass
                        await event.respond(reply)
        else:
            try:
                await sent.delete()
            except Exception:
                pass
            for _ch in _chunk_text(reply, 3900):
                await event.respond(_ch)
        logger.info(
            f"v2: streamed reply (mode={mode}, text len={len(reply)}, "
            f"edits={throttle.stats()})")
        # Voice mode (best-effort), same as the old send path.
        try:
            if gw.session_for(event.chat_id).voice_mode:
                from utils.voice_handler import send_voice_reply
                await send_voice_reply(event, reply)
        except Exception as e:
            logger.debug("voice reply skipped: %s", e)
        return result

    @client.on(events.NewMessage(func=_should_handle))
    async def gateway_side_path(event):
        """Side-by-side: run the gateway on this text and send its reply
        alongside the old agent's.  Only show the prefix if there were
        errors, so the user just sees the gateway's text in normal cases."""
        try:
            logger.info(f"v2: routing text from chat {event.chat_id}: {event.text[:60]}")

            # ── gateway slash commands ───────────────────────────────────
            # Deterministic: call the skill, reply with its result. No model
            # in the loop, so /task cannot silently no-op.
            if event.text.startswith("/"):
                _parts = event.text[1:].split()
                _cmd = _parts[0].lower() if _parts else ""
                _entry = _GATEWAY_SLASH.get(_cmd)
                if _entry:
                    _skill_name, _args = _entry
                    _skill = gw.registry.get(_skill_name)
                    if _skill is None:
                        await event.respond(f"/{_cmd} is not available right now")
                        return
                    _sess = gw.session_for(event.chat_id)
                    _ctx = CallContext(gateway=gw, session=_sess,
                                       chat_id=event.chat_id)
                    _out = _skill.fn(_args, ctx=_ctx)
                    if asyncio.iscoroutine(_out):
                        _out = await _out
                    await event.respond(str(_out))
                    return

            # ── reel/link flow ────────────────────────────────────────────
            import time as _t
            from utils.reel_dl import extract_reel_url
            _reel_url = extract_reel_url(event.text)
            if _reel_url:
                await _handle_reel_link(event, _reel_url)
                return
            _pend = _pending_reels.get(event.chat_id)
            if _pend and (_t.time() - _pend["ts"] < _REEL_PENDING_TTL):
                if _is_affirm(event.text):
                    _pending_reels.pop(event.chat_id, None)
                    await _explain_reel(event, _pend)
                    return
                if _is_neg(event.text):
                    _pending_reels.pop(event.chat_id, None)
                    _cleanup_reel(_pend)
                    await event.respond("no worries 👍")
                    return
                # neither yes nor no → leave it pending, handle normally
            elif _pend:
                _pending_reels.pop(event.chat_id, None)  # expired
                _cleanup_reel(_pend)

            # Per-turn status queue: the agent loop pushes tool events
            # into this; _with_thinking drains it and edits the spinner
            # so the user sees "reading CLAUDE.md..." / "read 4kb" /
            # "sending photo..." etc.  Each turn gets a fresh queue.
            status_q: asyncio.Queue = asyncio.Queue()

            async def _run(on_token=None):
                # Resolve reply context INSIDE the spinner — vision on a
                # replied-to photo/video takes seconds, and the user should
                # see the read receipt + "thinking…" during it, not silence.
                text, replied_to = await _resolve_reply_context(
                    event, status_q=status_q)
                if replied_to:
                    logger.info(
                        f"v2: chat {event.chat_id} reply-to {replied_to[:60]!r}"
                    )
                # Reply-to-photo/video injects a visual analysis into the
                # prompt; don't let the delegation guard scan that and
                # mis-route (e.g. to Myra) — Zara answers about the media.
                _media_reply = replied_to in ("[video]", "[photo]", "[voice]")
                return await gw.handle_user_message(
                    event.chat_id, text, status_q=status_q,
                    message_id=event.id, suppress_delegation=_media_reply,
                    on_token=on_token,
                )

            _stream_flag = int(_os.environ.get("ZARA_STREAMING_REPLIES", "0") or "0")
            if _stream_flag == 0:
                result = await _with_thinking(event, _run(), status_q=status_q)
                reply = _build_reply(result, event)
                if reply is None:
                    return
                try:
                    from core import group_chat as _rgn
                    _sn = gw.session_for(event.chat_id)
                    _g = _rgn.solo_girl(_sn) or ("zara" if getattr(_sn, "girl_chat", False)
                                                 and not _rgn.is_group(_sn) else None)
                    if _g:
                        _rgn.record_turn(getattr(event, "raw_text", "") or event.text, [(_g, reply)])
                except Exception:
                    pass
                if not await _send_group_reply(event, reply):
                    await event.respond(reply)
            else:
                # _streamed_reply owns the full send (edit-in-place finalize
                # + voice mode). Falling through to _build_reply + respond
                # would double-send, so return here for flag=1/2.
                await _streamed_reply(
                    event, _run,
                    "indicator" if _stream_flag == 2 else "full",
                    status_q=status_q)
                return
            # Voice mode: when toggled on for this chat (set_voice_mode skill),
            # also speak the reply. Incoming voice notes already get voice
            # replies; this extends that to text turns. Best-effort.
            try:
                if gw.session_for(event.chat_id).voice_mode:
                    from utils.voice_handler import send_voice_reply
                    await send_voice_reply(event, reply)
            except Exception as e:
                logger.warning(f"v2: voice-mode reply failed: {e}")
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

    def _is_video_msg(e) -> bool:
        if not (e.is_private and e.sender_id in ALLOWED_CHAT_IDS and e.media):
            return False
        # A video/animated sticker is BOTH .video and .sticker in Telethon.
        # Let the sticker handler own it (one short reaction); don't ALSO run
        # the frame-by-frame essay path here — that was the double reply.
        if getattr(e, "sticker", None):
            return False
        if getattr(e, "video", None) or getattr(e, "gif", None):
            return True
        doc = getattr(e.media, "document", None)
        mime = getattr(doc, "mime_type", "") if doc else ""
        return mime.startswith("video/")

    @client.on(events.NewMessage(func=_is_video_msg))
    async def gateway_video_path(event):
        """Handle an incoming video / reel attachment: download → sample
        frames → vision → gateway (with the caption as the question)."""
        try:
            import tempfile, os as _os
            from tools.video_tools import analyze_local_video
            # 2026-08-08: SAVE intent -> persist to saved_clips, skip vision+delete.
            _cap = (event.message.message or "").strip()
            if _is_save_intent(_cap):
                async with event.client.action(event.chat_id, "record-video"):
                    _sd = _os.path.join(_os.path.expanduser("~"),
                                        "zara_downloads", "saved_clips")
                    _os.makedirs(_sd, exist_ok=True)
                    _vp = await event.message.download_media(file=_sd)
                if not _vp:
                    await event.respond("[video] couldn't download that clip to save.")
                    return
                prompt = (f"[Owner asked to SAVE this video. It has been saved to "
                          f"{_vp}. Confirm briefly, in your natural voice, that "
                          f"it's saved and the filename "
                          f"({_os.path.basename(_vp)}).]\n\n{_cap or ''}")
                result = await gw.handle_user_message(
                    event.chat_id, prompt, suppress_delegation=True)
                reply = _strip_reply_prefix(result.assistant_text)
                await event.respond(reply)
                logger.info(f"v2 video: saved clip for chat {event.chat_id} -> {_vp}")
                return
            async with event.client.action(event.chat_id, "record-video"):
                d = tempfile.mkdtemp(prefix="vmsg_")
                path = await event.message.download_media(file=d)
                if not path:
                    await event.respond("[video] couldn't download that clip.")
                    return
                analysis = await analyze_local_video(path)
                try:
                    _os.remove(path)
                except Exception:
                    pass
            caption = (event.message.message or "").strip()
            if caption:
                # He asked something specific — answer it using the frames.
                prompt = (f"[The user sent a video clip. A frame-by-frame visual "
                          f"analysis of it:\n{analysis}\n]\n\n{caption}")
            else:
                # No caption = no question. React like a friend who just
                # watched it: ONE short natural line grounded in what actually
                # happens — NOT a summary of the obvious (he sent it, he knows),
                # NOT generic filler. He'll reply and ask if he wants detail.
                prompt = (f"[Owner sent a video clip with no caption. A "
                          f"frame-by-frame visual analysis of it, for YOUR eyes "
                          f"only — do NOT repeat it back:\n{analysis}\n]\n\n"
                          f"React the way a friend would after watching it — one "
                          f"short, natural line that shows you actually saw it and "
                          f"reacts to what's in it. Do NOT narrate or summarise "
                          f"what it shows. If it barely needs a reply, a tiny "
                          f"genuine reaction is fine.")
            # suppress_delegation: the prompt embeds the visual analysis, and
            # the work-delegation guard scans the whole prompt — words in the
            # description ("screen"/"interview"/…) were mis-routing "see this
            # video" to Myra (recruiter). Zara answers about the video herself.
            result = await gw.handle_user_message(
                event.chat_id, prompt, suppress_delegation=True)
            reply = _strip_reply_prefix(result.assistant_text)
            await _respond_media(event, reply, "[sent a video] " + (caption or ""))
            logger.info(f"v2 video: analysed clip for chat {event.chat_id} (errs={len(result.errors)})")
        except Exception as e:
            logger.exception(f"v2 video handler failed: {e}")
            try:
                await event.respond(f"[v2 video | ERROR] {type(e).__name__}: {e}")
            except Exception:
                pass

    def _is_photo_msg_v2(e) -> bool:
        """A photo Zara should answer: any DM from an allowed sender, or a
        group photo that mentions/replies to her.

        Stickers are documents rather than `.photo`, but animated ones set
        several media flags -- let the sticker handler keep those.

        The group rule is deliberately the same one `_should_handle` uses for
        text, so a photo and a message in the same group behave identically
        and she does not start narrating every image someone posts.
        """
        if getattr(e, "sticker", None):
            return False
        if not getattr(e, "photo", None):
            return False
        if e.is_private:
            return e.sender_id in ALLOWED_CHAT_IDS
        if not GROUP_CHATS_ENABLED:
            return False
        if not getattr(e, "mentioned", False):
            return False
        if ALLOWED_GROUP_IDS and e.chat_id not in ALLOWED_GROUP_IDS:
            return False
        return True

    @client.on(events.NewMessage(func=_is_photo_msg_v2))
    async def gateway_photo_path(event):
        """Incoming photo: download -> vision + OCR -> gateway.

        Until 2026-07-30 photos went to the v1 agent, so an image message
        could not reach the gateway's skills or its honesty rules at all --
        it saw 57 v1 tools instead of the full registry. Video and voice
        moved over earlier; this is the last one.
        """
        import tempfile, shutil as _sh
        try:
            from tools.video_tools import describe_image
            caption = (event.message.message or "").strip()
            d = tempfile.mkdtemp(prefix="pmsg_")
            try:
                async with event.client.action(event.chat_id, "typing"):
                    path = await event.message.download_media(file=d)
                    if not path:
                        await event.respond("[photo] couldn't download that image.")
                        return
                    # Both readers are blocking `requests` calls, so run them
                    # concurrently -- the slower one sets the latency, not the sum.
                    _girl = bool(getattr(
                        gw.session_for(event.chat_id), "girl_chat", False))
                    desc, ocr = await asyncio.gather(
                        asyncio.to_thread(
                            describe_image, path,
                            # Bounded on purpose. Asking for "detail" returned a
                            # 1800-2600 char inventory and cost 93-422s; this
                            # returns ~300 chars in 20-36s and still names the
                            # specific things worth reacting to (it read the
                            # anime title and episode off a screenshot). Zara
                            # needs a hook, not a transcript of the pixels.
                            "In at most 4 short sentences: what is this an "
                            "image of, and what are the few most specific "
                            "details in it (names, titles, numbers, on-screen "
                            "text) that someone reacting to it would notice? "
                            "No preamble, no bullet lists."),
                        asyncio.to_thread(_photo_ocr, path),
                    )
            finally:
                _sh.rmtree(d, ignore_errors=True)

            if not desc and not ocr:
                await event.respond("couldn't make out that image 😕")
                logger.warning(f"v2 photo: chat {event.chat_id} both vision and OCR empty")
                return

            prompt = _build_photo_prompt(desc, ocr, caption)
            # suppress_delegation: the description is part of the prompt and
            # the delegation guard scans the whole thing -- words inside an
            # image description were routing "look at this" to a sub-agent.
            result = await gw.handle_user_message(
                event.chat_id, prompt, message_id=event.id,
                suppress_delegation=True)
            reply = _strip_reply_prefix(result.assistant_text).strip()
            if result.errors:
                reply = (f"[v2 | errs={len(result.errors)} | "
                         f"{result.duration_ms}ms]\n\n{reply}")
            if not reply:
                # respond("") raises; an empty turn should not look like a crash.
                reply = "❤️"
            await _respond_media(event, reply, "[sent a photo] " + caption)
            logger.info(
                f"v2 photo: chat {event.chat_id} vision={len(desc)}c ocr={len(ocr)}c "
                f"caption={bool(caption)} rounds={result.rounds} "
                f"tools={len(result.tool_calls)} errs={len(result.errors)}")
        except Exception as e:
            logger.exception(f"v2 photo handler failed: {e}")
            try:
                await event.respond(f"[v2 photo | ERROR] {type(e).__name__}: {e}")
            except Exception:
                pass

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
                stt_lang = getattr(gw.session_for(event.chat_id), "stt_lang", "hybrid")
                text = transcribe_voice(path, lang=stt_lang)
                path.unlink(missing_ok=True)

            if not text:
                await event.respond("[voice] couldn't understand that. try again or send text.")
                return

            logger.info(f"v2 voice: transcribed '{text[:60]}...' from chat {event.chat_id}")

            result = await gw.handle_user_message(event.chat_id, text)
            reply = _strip_reply_prefix(result.assistant_text)
            if result.errors:
                reply = f"[v2 | errs={len(result.errors)} | {result.duration_ms}ms]\n\n{reply}"

            # You sent a voice note → Zara replies with voice (mirror the
            # modality). Falls back to text if TTS fails. This makes voice
            # "just work" without depending on a separate on/off toggle.
            # Group chat: six girls cannot share one voice note -> text each.
            if not await _send_group_reply(event, reply, text):
                _record_solo(event, reply, text)
                voice_ok = await send_voice_reply(event, reply)
                if not voice_ok:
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

    # ── MCP client ──────────────────────────────────────────────────────
    # Zara has served MCP since the start but could never consume it. Each
    # configured server's tools are discovered here and registered as normal
    # gateway Skills, so the registry, the long-tail promotion and the
    # honesty gates all treat them like her own. Absent config = no cost.
    # Held on the gateway so the sessions stay open for the process life.
    try:
        from core import mcp_client as _mcp
        gw._mcp_client = await _mcp.attach(gw)
    except Exception as _e:                                    # noqa: BLE001
        logger.warning("mcp client: attach skipped: %s", _e)

    # ── restart reconciliation ──────────────────────────────────────────
    # A delegation is an asyncio task; it dies with the process. Until now
    # that was SILENT — the job vanished, nothing called mark_done, and
    # Owner was left waiting on a result that could never arrive. (The PWA
    # already hid the ghost; the person was still never told.)
    #
    # Runs after the client is up so the message can actually be delivered,
    # and only reclaims entries whose owning pid is dead — zara-server and
    # discord_bot share this file and their live jobs are left alone.
    try:
        from core import agent_status as _as
        _orphans = _as.reclaim_orphans()
        if _orphans:
            # Re-queue, don't just mourn. run_agent spawns an in-memory
            # asyncio task, so an interrupted delegation is simply gone --
            # but core.team_tasks is a sqlite-backed queue that already
            # survives restarts (cron drains it @every 1m, and its own
            # _requeue_stale hands back rows a crash left 'running'). So the
            # durable path already existed; run_agent just never used it.
            # Hand the orphan over rather than building a second resume
            # mechanism that would need its own retry ceiling and its own
            # bugs. Retries are bounded by team_tasks.MAX_ATTEMPTS.
            _resume = (_os.environ.get("ZARA_RESUME_JOBS", "1") or "1") != "0"
            _requeued = []
            if _resume:
                from core import team_tasks as _tt
                for _r in _orphans:
                    _task = (_r.get("task") or "").strip()
                    # Skip the ones we cannot honestly re-run: no task text
                    # means nothing to hand the agent.
                    if not _task:
                        continue
                    try:
                        _tid, _pos = _tt.enqueue(
                            _task, _r.get("agent") or "auto", _r.get("chat_id"))
                        _requeued.append((_r, _tid, _pos))
                    except Exception as _e:                    # noqa: BLE001
                        logger.warning("restart: could not re-queue %s: %s",
                                       _r.get("agent"), _e)
            _note = _as.describe_orphans(
                _orphans, requeued=[t for _, t, _p in _requeued])
            _targets = {r.get("chat_id") for r in _orphans if r.get("chat_id")}
            if not _targets and ALLOWED_CHAT_IDS:
                _targets = {ALLOWED_CHAT_IDS[0]}
            for _cid in _targets:
                try:
                    await client.send_message(int(_cid), _note, parse_mode="html")
                except Exception as _e:
                    logger.warning("restart: could not report orphans to %s: %s",
                                   _cid, _e)
            logger.info("restart: %d interrupted run(s), %d re-queued",
                        len(_orphans), len(_requeued))
    except Exception as _e:                                    # noqa: BLE001
        logger.warning("restart reconciliation skipped: %s", _e)

    await client.run_until_disconnected()


def main():
    print("🤖 Self-Modifying Android Agent Starting (v2 — gateway sidecar)...")
    _check_ollama()
    asyncio.run(run())


if __name__ == "__main__":
    with SingleInstance(LOCK_FILE):
        main()
