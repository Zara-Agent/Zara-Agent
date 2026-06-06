"""
main.py — Entry point.
Wires all modules together, connects Telethon, starts background tasks,
and runs the bot until disconnected.

INTEGRATION ORDER (important):
  1. client connected
  2. agent_mod.telethon_client set
  3. register_telegram_tools  ← populates agent_mod._TG_REGISTRY
  4. register_tool_engine     ← adds engine tools + restores persisted custom tools
  5. register_handlers        ← AndroidAgent() created here; _define_tools() reads _TG_REGISTRY
"""
import asyncio
import logging
import subprocess
import threading
from pathlib import Path

from telethon import TelegramClient
from telethon.sessions import StringSession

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

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(Path(DATA_DIR) / "agent.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ── Ollama sanity check ────────────────────────────────────────────────────────
def _check_ollama():
    import requests
    try:
        r      = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL in models:
            print(f"✅ Model: {MODEL}")
        else:
            print(f"⚠️  Model '{MODEL}' not found. Available: {models}")
    except Exception as e:
        print(f"⚠️  Ollama: {e}")


# ── Cloudflare tunnel ──────────────────────────────────────────────────────────
def _start_tunnel():
    """Start the cloudflared tunnel.  Idempotent: kills any existing
    'cloudflared tunnel run agent' processes first so we don't
    accumulate duplicates on bot restarts."""
    try:
        import shutil, subprocess as _sp
        if not shutil.which("cloudflared"):
            print("⚠️  cloudflared not found — webhook only on local network")
            return
        try:
            _sp.run(["pkill", "-9", "-f", "cloudflared tunnel run agent"],
                    check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
        except Exception:
            pass
        import time as _t; _t.sleep(0.5)
        _sp.Popen(
            ["cloudflared", "tunnel", "run", "agent"],
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        print("🌐 Cloudflare tunnel started")
    except Exception as e:
        logger.error(f"Tunnel start error: {e}")


# ── main coroutine ─────────────────────────────────────────────────────────────
async def run():
    # ── connect Telethon ──────────────────────────────────────────────────────
    from telethon.network import ConnectionTcpAbridged

    client_kwargs = dict(
        api_id=TELETHON_API_ID,
        api_hash=TELETHON_API_HASH,
        connection_retries=5,
        retry_delay=10,
        timeout=30,
        connection=ConnectionTcpAbridged,
    )

    if TELETHON_SESSION:
        client = TelegramClient(StringSession(TELETHON_SESSION), **client_kwargs)
        await client.connect()
        if not await client.is_user_authorized():
            print("⚠️  Session expired — re-authenticating...")
            await client.start()
            print(f"\n✅ New session string:\n{client.session.save()}\n")
        else:
            print("✅ Telethon connected (existing session)")
    else:
        client = TelegramClient(StringSession(), **client_kwargs)
        await client.start()
        print(f"\n✅ Save this as TELETHON_SESSION:\n{client.session.save()}\n")

    # Fetch dialogs to populate Telethon's internal entity cache
    try:
        logger.info("Fetching dialogs to populate entity cache...")
        dialogs = await client.get_dialogs(limit=50)
        logger.info(f"Successfully fetched {len(dialogs)} dialogs to populate cache.")
    except Exception as de:
        logger.warning(f"Failed to fetch dialogs on startup: {de}")

    # Pre-resolve ALLOWED_CHAT_IDS so Telethon caches them and avoids entity errors
    for chat_id in ALLOWED_CHAT_IDS:
        try:
            entity = await client.get_entity(chat_id)
            print(f"✅ Resolved ALLOWED_CHAT_ID entity: {chat_id} ({getattr(entity, 'username', 'no username')})")
        except Exception as e:
            logger.warning(f"Could not pre-resolve ALLOWED_CHAT_ID {chat_id}: {e}")

    # ── inject client into modules that need it ───────────────────────────────
    agent_mod.telethon_client        = client
    proactive_mod.telethon_client    = client
    german_tutor_mod.telethon_client = client
    # ── inject client into sub-agent modules ─────────────────────────────────
    subagent_mod.telethon_client = client

    # ── register Telegram user-account tools ──────────────────────────────────
    # Must happen BEFORE register_handlers() so AndroidAgent._define_tools()
    # can see all entries in _TG_REGISTRY.
    try:
        from tools.telegram_tools import register_telegram_tools
        register_telegram_tools(client, agent_mod._TG_REGISTRY)
        print(f"✅ telegram_tools registered ({len(agent_mod._TG_REGISTRY)} tools)")
    except ImportError:
        logger.warning("telegram_tools.py not found — Telegram user-account tools unavailable")
    except Exception as e:
        logger.error(f"telegram_tools registration failed: {e}", exc_info=True)

    # ── register self-healing tool engine ─────────────────────────────────────
    try:
        from tools.tool_engine import register_tool_engine
        register_tool_engine(
            client,
            agent_mod._TG_REGISTRY,
            ollama_url=OLLAMA_GENERATE_URL,   # uses /api/generate (not /api/chat)
            model=MODEL,
        )
        print(f"✅ tool_engine registered — total registry: {len(agent_mod._TG_REGISTRY)} tools")
    except ImportError:
        logger.warning("tool_engine.py not found — dynamic tool creation unavailable")
    except Exception as e:
        logger.error(f"tool_engine registration failed: {e}", exc_info=True)

    # ── shared state dict for webhook ─────────────────────────────────────────
    app_state = {"telethon_client": client, "ubuntu_ip": None}

    # ── sticker cache ─────────────────────────────────────────────────────────
    sticker_cache = StickerCache()
    agent_mod._sticker_cache = sticker_cache
    asyncio.create_task(sticker_cache.load(client))

    # ── proactive messenger ───────────────────────────────────────────────────
    memory = ConversationMemory()
    pm     = ProactiveMessenger(memory)
    asyncio.create_task(pm.run())

    # ── sensory autonomy & self-healing loop ──────────────────────────────────
    from proactive import SensoryAutonomyLoop
    sal = SensoryAutonomyLoop(memory)
    asyncio.create_task(sal.run())

    # ── nightly job applier loop ──────────────────────────────────────────────
    from proactive import NightlyJobApplier
    applier = NightlyJobApplier()
    asyncio.create_task(applier.run())

    # ── cognitive reflection dreaming loop ────────────────────────────────────
    from proactive import DreamingLoop
    dreamer = DreamingLoop(memory)
    asyncio.create_task(dreamer.run())

    # ── Routine Scheduler Loop ────────────────────────────────────────────────
    from proactive import RoutineSchedulerLoop
    scheduler = RoutineSchedulerLoop(memory)
    asyncio.create_task(scheduler.run())

    # ── channel monitor ───────────────────────────────────────────────────────
    channel_monitor = ChannelMonitor()

    # ── webhook server ────────────────────────────────────────────────────────
    asyncio.create_task(start_webhook(app_state))

    # ── German tutor ──────────────────────────────────────────────────────────
    gt = GermanTutor()
    asyncio.create_task(gt.run())

    # ── Cloudflare tunnel (background thread) ─────────────────────────────────
    threading.Thread(target=_start_tunnel, daemon=True).start()

    # ── memory layer (v1 path) ────────────────────────────────────────────
    from memory_layer.store import Store
    memory_store = Store()  # cwd() / .memory/

    # ── register Telegram handlers ────────────────────────────────────────────
    # AndroidAgent() is created here; its _define_tools() reads _TG_REGISTRY
    # which is already fully populated above.  Pass memory_store so the v1
    # path also writes to the markdown store (Phase 13).
    register_handlers(client, channel_monitor, memory_store=memory_store)

    # ── startup summary ───────────────────────────────────────────────────────
    tg_count  = len(agent_mod._TG_REGISTRY)
    print("✅ Ready! Running as your user account.")
    print(f"🔧 Total tool registry: {tg_count} tools in _TG_REGISTRY")
    print(
        f"💬 Proactive messaging: {'ON' if PROACTIVE_ENABLED else 'OFF'} "
        f"({PROACTIVE_MIN_HOURS}–{PROACTIVE_MAX_HOURS}h gap)"
    )
    print(
        f"🇩🇪 German tutor: daily tip at {GERMAN_TIP_HOUR:02d}:00 | "
        f"category #{gt._get_category_index() % 5}"
    )
    print(f"🧬 Gene pool: {GENE_POOL_PATH}")
    subagent_count = len(subagent_mod.list_agents())
    print(f"🤖 Sub-agents registered: {subagent_count} "
          f"({', '.join(a['name'] for a in subagent_mod.list_agents())})")

    await client.run_until_disconnected()


# ── entry point ────────────────────────────────────────────────────────────────
def main():
    print("🤖 Self-Modifying Android Agent Starting...")
    _check_ollama()
    asyncio.run(run())


if __name__ == "__main__":
    with SingleInstance(LOCK_FILE):
        main()
