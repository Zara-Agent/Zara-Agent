"""discord_bot.py — Zara on Discord, one bot per agent.

Runs N discord.py clients in ONE process (Zara + each sub-agent), all
sharing ONE memory-wired Gateway and the same ``~/.memory`` brain as the
Telegram bot (main_v2) and the PWA. Each agent appears as its OWN bot
(name + avatar): Zara handles general chat (full persona + memory +
delegation); the others (Rhea/Sia/Zoya/Nova/Myra) run their sub-agent
directly when DM'd or @mentioned, and reply as themselves.

Why Discord: not blocked in India, official/ToS-safe bots, an OUTBOUND
websocket (no public URL / open port needed — ideal on the phone), native
file uploads, and per-agent identities are first-class.

Tokens come ONLY from the environment (~/.agent_env), never hard-coded:
  DISCORD_TOKEN_ZARA / _RHEA / _SIA / _ZOYA / _NOVA / _MYRA
Restrict who is answered with DISCORD_OWNER_ID (your Discord user id).

SETUP (once):
  1. For each agent, create an Application at https://discord.com/developers
     → Bot → Reset Token → copy it; enable the "MESSAGE CONTENT INTENT".
  2. Put the tokens in ~/.agent_env (DISCORD_TOKEN_ZARA=... etc).
  3. Invite every bot to ONE private server: OAuth2 → URL Generator →
     scope "bot" → perms: View Channels, Send Messages, Attach Files,
     Read Message History → open each URL, add to your server.
  4. Run:  cd ~/files && python discord_bot.py
"""
from __future__ import annotations

import asyncio
import logging
import time  # 2026-07-24: throttle GH 401 warning
import os
import re
import subprocess
from pathlib import Path

import discord

from core.config import (
    DISCORD_TOKENS, DISCORD_AGENT_MAP, DISCORD_OWNER_ID, DISCORD_CHAT_ID,
    DISCORD_CHANNEL_OWNERS, MODEL, EVOLUTION_MODEL, OLLAMA_URL, DATA_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("discord_bot")

_MAX = 1990  # Discord hard cap is 2000 chars/message

# Live discord.py clients by pet name, the canonical→pet reverse map, and the
# last channel a bot was addressed in (so delegated results land in the right
# place). Populated at startup / per message.
_clients: dict = {}
_CANON2PET = {v: k for k, v in DISCORD_AGENT_MAP.items()}
_state = {"channel_id": None, "last_doc_id": None}


# ── shared gateway (memory-wired, same Zara as the bot + PWA) ─────────────────
_gw = None


async def _build_gateway():
    """Build the FULL memory-wired Gateway — persona (build_system_prompt),
    per-day markdown Store + semantic recall, bootstrap memory, write-gate.
    Shares ``~/files/.memory`` with main_v2 + the PWA (same cwd). Mirrors
    main_v2._build_gateway minus the telethon-only tools. All None-safe."""
    from gateway.gateway import Gateway, GatewayConfig, ollama_llm
    from gateway.agent_loop import round_budget
    from core.system_prompt import build_system_prompt

    cfg = GatewayConfig(
        # 2026-07-30: bumped 16384 -> 65536, same fix as main_v2.py --
        # the inline tool-description system prompt alone was already
        # bigger than 16384 tokens, trimming conversation history to
        # nothing on every turn.
        model=MODEL, temperature=0.7, num_ctx=65536,
        # 6 was the live cap everywhere; the loop's own default
        # (8) was never reached. She ran out mid-run_agent on
        # 2026-08-18 and reported budget exhaustion instead of
        # delegating. Env-tunable now — see round_budget().
        max_tool_rounds=round_budget("ZARA_MAX_TOOL_ROUNDS", 12),
        owner="Owner",
        # Discord surface: tells her she has channel/file/voice/reminder tools
        # and <@id> mentions — NOT the telethon cross-chat tools / tg:// syntax.
        persona=lambda cid=None: build_system_prompt(cid, surface="discord"),
        data_dir=Path(DATA_DIR), ollama_url=OLLAMA_URL,
    )
    llm = await ollama_llm(cfg.ollama_url)

    memory = None
    try:
        from legacy.memory import ConversationMemory
        memory = ConversationMemory()
    except Exception as e:  # noqa: BLE001
        logger.warning("ConversationMemory unavailable: %s", e)

    memory_store = bootstrap_store = None
    try:
        from memory_layer.store import Store
        memory_store = Store()
        import os as _sem_os
        if _sem_os.environ.get("ZARA_SEMANTIC_MEMORY", "0") == "1":
            try:
                from memory_layer.semantic import SemanticIndex
                memory_store.semantic = SemanticIndex(memory_store.base_dir, ollama_url=OLLAMA_URL)
                memory_store.on_append = memory_store.semantic.embed_turn_bg
            except Exception as e:  # noqa: BLE001
                logger.warning("semantic index unavailable: %s", e)
    except Exception as e:  # noqa: BLE001
        logger.warning("memory store unavailable: %s", e)
    try:
        from memory_layer.bootstrap import BootstrapStore
        bootstrap_store = BootstrapStore()
    except Exception as e:  # noqa: BLE001
        logger.warning("bootstrap store unavailable: %s", e)

    gw = Gateway(cfg, llm, memory=memory, memory_store=memory_store,
                 bootstrap_store=bootstrap_store, write_gates={})
    try:
        from gateway.gateway import register_web_skills
        register_web_skills(gw)
    except Exception as e:  # noqa: BLE001
        logger.warning("register_web_skills failed: %s", e)
    try:
        _register_discord_send(gw)
    except Exception as e:  # noqa: BLE001
        logger.warning("register_discord_send failed: %s", e)
    try:
        _register_discord_extras(gw)
    except Exception as e:  # noqa: BLE001
        logger.warning("register_discord_extras failed: %s", e)
    try:
        _register_tool_engine_discord(gw)   # meta-tooling (create_tool), no telethon
    except Exception as e:  # noqa: BLE001
        logger.warning("register_tool_engine_discord failed: %s", e)
    try:
        _register_discord_native(gw)        # read/search/react/pin/embed/dm/thread/status/member
    except Exception as e:  # noqa: BLE001
        logger.warning("register_discord_native failed: %s", e)
    return gw


def _register_discord_send(gw):
    """Native send_file/send_photo for the Discord gateway. The Telegram
    versions need telethon (absent here); these upload to the active Discord
    channel via Zara's client, and fall back to a download LINK if that
    fails — so 'send me the file' always reaches Owner."""
    from gateway.skill import Skill

    async def _send_file_fn(args, *, ctx):
        path = (args.get("path") or args.get("file_path") or "").strip()
        if not path:
            return "[error] path is required"
        p = Path(path).expanduser()
        cid = _state.get("channel_id")
        client = _acting_client()
        chan = client.get_channel(cid) if (client and cid) else None
        if p.is_file() and chan is not None:
            try:
                await chan.send(file=discord.File(str(p)))
                return f"sent {p.name} to the channel ✅"
            except Exception as e:  # noqa: BLE001
                logger.warning("discord send_file failed: %s", e)
        try:
            from core import filelinks
            url = filelinks.share(str(p))
            if url:
                return f"📎 {p.name} — download: {url}"
        except Exception:  # noqa: BLE001
            pass
        return f"[error] couldn't send or link {path}"

    schema = {"properties": {"path": {"type": "string",
              "description": "path of the file to send"}}, "required": ["path"]}
    existing = {s.name for s in gw.registry.all()}
    for nm in ("send_file", "send_photo"):
        if nm in existing:
            continue
        gw.registry.add(Skill(
            nm, "Send a file to the current Discord channel (uploads it; "
            "falls back to a download link if upload fails). Pass the file path.",
            schema, _send_file_fn, category="messaging", always_on=True,
            tags=["discord", "file", "send"]))

    async def _speak_fn(args, *, ctx):
        text = (args.get("text") or "").strip()
        if not text:
            return "[error] nothing to speak"
        cid = _state.get("channel_id")
        client = _acting_client()
        chan = client.get_channel(cid) if (client and cid) else None
        if chan is None:
            return "[error] no active channel"
        ok = await _speak_to_channel(chan, text)
        return "spoke it 🔊" if ok else "[error] voice synthesis failed"

    if "speak" not in existing:
        gw.registry.add(Skill(
            "speak", "Speak text aloud as a voice note in the current Discord "
            "channel (auto-picks a Hindi voice for Devanagari text, else "
            "English). Use when Owner wants something said/read aloud.",
            {"properties": {"text": {"type": "string"}}, "required": ["text"]},
            _speak_fn, category="messaging", always_on=True,
            tags=["discord", "voice", "tts", "speak"]))


# ── Discord-native reminders (self-contained) ────────────────────────────────
# The shared cron reminder tick runs in the MAIN bot, fires to (dead) Telegram,
# and even drops one-shots when the send fails. So Discord keeps its own store
# + poller and only drops a reminder once it's actually delivered here.
_DR_PATH = Path(DATA_DIR) / "discord_reminders.json"


def _dr_load() -> list:
    import json
    try:
        return json.loads(_DR_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _dr_save(items: list) -> None:
    import json
    try:
        _DR_PATH.parent.mkdir(parents=True, exist_ok=True)
        _DR_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("discord reminders save failed: %s", e)


def _dr_add(channel_id: int, schedule: str, text: str) -> dict:
    import uuid
    from cron.reminders import _parse_oneshot, _compute_next_fire
    schedule = (schedule or "").strip()
    if not (text or "").strip():
        raise ValueError("reminder text is empty")
    oneshot = _parse_oneshot(schedule)        # raises CronError on bad @at
    if oneshot is not None:
        nf, once = oneshot, True
    else:
        nf, once = _compute_next_fire(schedule), False   # validates recurring
    item = {"id": uuid.uuid4().hex[:8], "channel_id": int(channel_id),
            "schedule": schedule, "text": text.strip(),
            "next_fire": nf, "once": once, "enabled": True}
    items = _dr_load()
    items.append(item)
    _dr_save(items)
    return item


async def _dr_tick():
    import time
    items = _dr_load()
    if not items:
        return
    now = time.time()
    changed, drop = False, []
    client = _clients.get("zara")
    for r in items:
        if not r.get("enabled", True) or now < r.get("next_fire", 0):
            continue
        chan = client.get_channel(int(r["channel_id"])) if (
            client and r.get("channel_id")) else None
        if chan is None:
            continue  # channel not reachable yet → retry next tick, don't drop
        try:
            await chan.send(f"⏰ {r.get('text', '')}")
        except Exception:  # noqa: BLE001
            logger.warning("reminder fire failed for %s", r.get("id"))
            continue
        if r.get("once"):
            drop.append(r["id"])
            changed = True
            continue
        try:
            from cron.reminders import _compute_next_fire
            r["next_fire"] = _compute_next_fire(r["schedule"], after=now)
            changed = True
        except Exception:  # noqa: BLE001
            r["enabled"] = False
            changed = True
    if drop:
        items = [r for r in items if r["id"] not in drop]
    if changed:
        _dr_save(items)


# ── Scheduled sub-agent tasks → Discord channels ─────────────────────────────
_SA_PATH = Path(DATA_DIR) / "discord_scheduled_agents.json"


def _sa_load() -> list:
    import json
    try:
        return json.loads(_SA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _sa_save(items: list) -> None:
    import json
    try:
        _SA_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SA_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("scheduled-agents save failed: %s", e)


def _sa_add(channel_id: int, agent: str, task: str, schedule: str) -> dict:
    import uuid
    from cron.reminders import _parse_oneshot, _compute_next_fire
    canonical = DISCORD_AGENT_MAP.get((agent or "").lower(), (agent or "").lower())
    schedule = (schedule or "").strip()
    if not (task or "").strip():
        raise ValueError("task is empty")
    oneshot = _parse_oneshot(schedule)
    if oneshot is not None:
        nf, once = oneshot, True
    else:
        nf, once = _compute_next_fire(schedule), False
    item = {"id": uuid.uuid4().hex[:8], "channel_id": int(channel_id),
            "agent": canonical, "task": task.strip(), "schedule": schedule,
            "next_fire": nf, "once": once, "enabled": True}
    items = _sa_load()
    items.append(item)
    _sa_save(items)
    return item


async def _sa_run_one(item: dict):
    import agents.subagent_base as sab
    canonical = item.get("agent", "")
    try:
        res = await sab.SubAgentRunner.run(
            canonical, item.get("task", ""), {"gateway": _gw}, None)
    except Exception as e:  # noqa: BLE001
        logger.warning("scheduled agent %s failed: %s", canonical, e)
        return
    petkey = _CANON2PET.get(canonical, "zara")
    client = _clients.get(petkey) or _clients.get("zara")
    chan = client.get_channel(int(item["channel_id"])) if client else None
    if chan is None:
        zc = _clients.get("zara")
        chan = zc.get_channel(int(item["channel_id"])) if zc else None
    if chan is None:
        return
    body, files = _result_body(res)
    await _send(chan, body, files=files)


async def _sa_tick():
    import time
    items = _sa_load()
    if not items:
        return
    now = time.time()
    changed, drop = False, []
    for r in items:
        if not r.get("enabled", True) or now < r.get("next_fire", 0):
            continue
        logger.info("scheduled-agent firing: %s (%s)", r.get("agent"), r.get("id"))
        asyncio.create_task(_sa_run_one(dict(r)))
        if r.get("once"):
            drop.append(r["id"])
            changed = True
            continue
        try:
            from cron.reminders import _compute_next_fire
            r["next_fire"] = _compute_next_fire(r["schedule"], after=now)
            changed = True
        except Exception:  # noqa: BLE001
            r["enabled"] = False
            changed = True
    if drop:
        items = [r for r in items if r["id"] not in drop]
    if changed:
        _sa_save(items)


def _register_discord_extras(gw):
    """Discord-native reminders + portfolio + scheduled agents — the builtins
    use telethon / the main-bot cron, both unavailable here."""
    from gateway.skill import Skill

    def _schedule_reminder_fn(args, *, ctx):
        from cron.schedule import CronError
        cid = _state.get("channel_id")
        if not cid:
            return "[error] no active channel to bind the reminder to"
        try:
            item = _dr_add(cid, args.get("schedule", ""), args.get("text", ""))
        except CronError as e:
            return f"[error] bad schedule: {e}"
        except ValueError as e:
            return f"[error] {e}"
        return (f"reminder set ✅ ({item['schedule']}): {item['text']} "
                f"[id={item['id']}]")

    def _list_reminders_fn(args, *, ctx):
        items = _dr_load()
        if not items:
            return "no reminders set"
        return "\n".join(f"• [{r['id']}] {r['schedule']} — {r['text']}"
                         for r in items)

    def _cancel_reminder_fn(args, *, ctx):
        rid = (args.get("reminder_id") or args.get("id") or "").strip()
        items = _dr_load()
        before = len(items)
        items = [r for r in items if r.get("id") != rid]
        if len(items) < before:
            _dr_save(items)
            return f"cancelled reminder {rid}"
        return f"no reminder with id {rid}"

    async def _portfolio_fn(args, *, ctx):
        from core import portfolio
        store = portfolio.get_store()
        report = portfolio.report_text(store)
        by = "country" if str(args.get("by", "city")).lower().startswith("coun") else "city"
        try:
            path = portfolio.render_graph(store, by=by)
        except Exception as e:  # noqa: BLE001
            return report + f"\n\n[chart render failed: {e}]"
        if not path:
            return report
        cid = _state.get("channel_id")
        client = _acting_client()
        chan = client.get_channel(cid) if (client and cid) else None
        if chan is not None:
            try:
                await chan.send(content=f"📊 Portfolio views by {by}",
                                file=discord.File(str(path)))
                return report + "\n\n(chart posted above 📈)"
            except Exception as e:  # noqa: BLE001
                logger.warning("portfolio chart send failed: %s", e)
        try:
            from core import filelinks
            url = filelinks.share(str(path))
            if url:
                return report + f"\n\n📎 chart: {url}"
        except Exception:  # noqa: BLE001
            pass
        return report

    def _schedule_agent_task_fn(args, *, ctx):
        from cron.schedule import CronError
        cid = _state.get("channel_id")
        if not cid:
            return "[error] no active channel"
        agent = (args.get("agent") or "").strip()
        if agent.lower() not in _CANON2PET and agent.lower() not in DISCORD_AGENT_MAP:
            return ("[error] unknown agent — use coder/Rhea, reasoner/Sia, "
                    "researcher/Zoya, recruiter/Myra, ml_intern/Nova")
        try:
            item = _sa_add(cid, agent, args.get("task", ""), args.get("schedule", ""))
        except CronError as e:
            return f"[error] bad schedule: {e}"
        except ValueError as e:
            return f"[error] {e}"
        return (f"scheduled ✅ {item['agent']} on '{item['schedule']}' in this "
                f"channel [id={item['id']}]: {item['task'][:80]}")

    def _list_scheduled_tasks_fn(args, *, ctx):
        items = _sa_load()
        if not items:
            return "no scheduled agent tasks"
        return "\n".join(f"• [{r['id']}] {r['agent']} · {r['schedule']} — "
                         f"{r['task'][:70]}" for r in items)

    def _cancel_scheduled_task_fn(args, *, ctx):
        tid = (args.get("task_id") or args.get("id") or "").strip()
        items = _sa_load()
        before = len(items)
        items = [r for r in items if r.get("id") != tid]
        if len(items) < before:
            _sa_save(items)
            return f"cancelled scheduled task {tid}"
        return f"no scheduled task with id {tid}"

    specs = [
        ("schedule_reminder",
         "Set a reminder that pings you in THIS Discord channel. Translate "
         "timing into 'schedule': one-time '@in 30m'/'@in 2h'/'@in 1d' or "
         "'@at 17:00'; recurring '@every 15m'/'0 8 * * *'. Fires automatically.",
         {"properties": {"schedule": {"type": "string"}, "text": {"type": "string"}},
          "required": ["schedule", "text"]}, _schedule_reminder_fn),
        ("list_reminders", "List your reminders (id, schedule, text).",
         {"properties": {}, "required": []}, _list_reminders_fn),
        ("cancel_reminder", "Cancel a reminder by its id.",
         {"properties": {"reminder_id": {"type": "string"}}, "required": ["reminder_id"]},
         _cancel_reminder_fn),
        ("portfolio_analytics",
         "Show portfolio-site analytics (visits, locations, inquiries) and POST "
         "the chart image to this channel. by='country' for a country breakdown.",
         {"properties": {"by": {"type": "string", "default": "city"}}, "required": []},
         _portfolio_fn),
        ("schedule_agent_task",
         "Schedule a SUB-AGENT to RUN automatically on a schedule and post its "
         "result to THIS channel (use this, NOT schedule_reminder, for recurring "
         "WORK like 'Zoya: AI news every weekday 9am', 'Rhea: run tests each "
         "morning'). schedule = cron/@every ('0 9 * * 1-5', '@every 6h') or "
         "one-time ('@in 2h', '@at 17:00'). agent = coder/Rhea, reasoner/Sia, "
         "researcher/Zoya, recruiter/Myra, ml_intern/Nova.",
         {"properties": {"schedule": {"type": "string"}, "agent": {"type": "string"},
                         "task": {"type": "string"}},
          "required": ["schedule", "agent", "task"]}, _schedule_agent_task_fn),
        ("list_scheduled_tasks", "List recurring sub-agent tasks (id, agent, schedule, task).",
         {"properties": {}, "required": []}, _list_scheduled_tasks_fn),
        ("cancel_scheduled_task", "Cancel a scheduled sub-agent task by its id.",
         {"properties": {"task_id": {"type": "string"}}, "required": ["task_id"]},
         _cancel_scheduled_task_fn),
    ]
    gw.registry.remove("snooze_reminder")  # operates on the shared store; N/A here
    for nm, desc, schema, fn in specs:
        gw.registry.remove(nm)  # drop telethon/cron builtin if present
        gw.registry.add(Skill(nm, desc, schema, fn,
                              category="messaging", always_on=True, tags=["discord"]))


def _register_tool_engine_discord(gw):
    """Port the meta-tooling engine to Discord — the same engine main_v2 uses,
    but with NO telethon client (client=None). Zara can write + run custom
    Python tools at runtime here; generated tools use Python stdlib + helpers
    (json, Path, requests…) but not a Telegram client. Created tools are run
    via the generic `call_tool` dispatcher, so they're usable the instant
    they're made (no re-registration needed)."""
    from gateway.skill import Skill
    try:
        from tools.tool_engine import register_tool_engine
    except Exception as e:  # noqa: BLE001
        logger.warning("tool_engine import unavailable: %s", e)
        return
    reg = {}
    try:
        # the engine appends '/api/generate' itself, so give it the base host
        # (OLLAMA_URL is the full .../api/chat endpoint).
        _ollama_base = OLLAMA_URL.split("/api/")[0]
        # codegen runs on the STRONG cloud model (glm-5.2) so the skills she
        # writes actually work — chat stays on the small local model.
        register_tool_engine(None, reg, ollama_url=_ollama_base, model=EVOLUTION_MODEL)
    except Exception as e:  # noqa: BLE001
        logger.warning("register_tool_engine (discord) failed: %s", e)
        return

    def _wrap(name):
        async def skill_fn(args, *, ctx):
            try:
                return await reg[name]["fn"](dict(args or {}))
            except Exception as e:  # noqa: BLE001
                return f"[error] {name}: {e}"
        skill_fn.__name__ = f"te_{name}"
        return skill_fn

    specs = [
        ("design_tool",
         "Create a NEW custom Python tool from a plain-English description — the "
         "LLM writes, validates and registers it; then run it with call_tool. "
         "Plain Python only (no Telegram client on Discord).",
         {"properties": {"name": {"type": "string"}, "description": {"type": "string"},
                         "schema_hint": {"type": "string"}, "persist": {"type": "boolean"}},
          "required": ["name", "description"]}),
        ("register_raw_tool",
         "Register a custom tool from hand-written Python body code (no LLM). The "
         "body receives (params) and returns a dict; plain Python only.",
         {"properties": {"name": {"type": "string"}, "description": {"type": "string"},
                         "code": {"type": "string"}, "persist": {"type": "boolean"}},
          "required": ["name", "description", "code"]}),
        ("fix_tool", "Re-generate a broken custom tool with self-healing.",
         {"properties": {"name": {"type": "string"}, "problem": {"type": "string"},
                         "new_description": {"type": "string"}}, "required": ["name", "problem"]}),
        ("test_tool", "Run a tool with test params and see its raw output.",
         {"properties": {"name": {"type": "string"}, "test_params": {"type": "object"}},
          "required": ["name"]}),
        ("show_tool_code", "Show the source code of a custom tool.",
         {"properties": {"name": {"type": "string"}}, "required": ["name"]}),
        ("list_tools", "List registered tools (filter? all|custom|builtin).",
         {"properties": {"filter": {"type": "string"}}, "required": []}),
    ]
    existing = {s.name for s in gw.registry.all()}
    for nm, desc, schema in specs:
        if nm in reg and nm not in existing:
            gw.registry.add(Skill(nm, desc, schema, _wrap(nm),
                                  category="tooling", always_on=True, tags=["meta", "tool"]))

    def _test_ok(tr):
        # success = the engine ran it AND the tool didn't report its own error
        if not isinstance(tr, dict):
            return "error" not in str(tr).lower()
        if tr.get("status") != "ok":
            return False
        data = tr.get("data")
        if isinstance(data, dict) and data.get("status") == "error":
            return False
        return True

    created = set()  # custom skills we made — only these get auto-healed on call

    async def _call_tool_fn(args, *, ctx):
        name = (args.get("name") or "").strip()
        if name not in reg:
            return f"[error] no tool named '{name}' — use list_tools to see what exists"
        params = args.get("params")
        if not isinstance(params, dict):
            params = {k: v for k, v in (args or {}).items() if k not in ("name", "params")}
        try:
            return await reg[name]["fn"](params)
        except Exception as e:  # noqa: BLE001
            # self-heal: a custom skill that crashed → regenerate + retry once
            if name in created and "fix_tool" in reg:
                try:
                    await reg["fix_tool"]["fn"]({"name": name, "problem": str(e), "persist": True})
                    return await reg[name]["fn"](params)
                except Exception as e2:  # noqa: BLE001
                    return f"[error] {name} crashed and self-heal failed: {e2}"
            return f"[error] {name}: {e}"

    async def _build_skill_fn(args, *, ctx):
        """design → run-test → auto-fix (×3) → persist: a guaranteed-working,
        saved skill (the self-healing skill library)."""
        name = (args.get("name") or "").strip()
        desc = (args.get("description") or "").strip()
        if not name or not desc:
            return "[error] need a name + description"
        tp = args.get("test_params") if isinstance(args.get("test_params"), dict) else {}
        d = await reg["design_tool"]["fn"]({
            "name": name, "description": desc,
            "schema_hint": args.get("schema_hint", ""), "persist": True})
        if isinstance(d, dict) and d.get("status") == "error":
            return f"[error] couldn't design '{name}': {d.get('message')}"
        created.add(name)
        last = ""
        for _ in range(3):
            tr = await reg["test_tool"]["fn"]({"name": name, "test_params": tp})
            if _test_ok(tr):
                return (f"✅ '{name}' built, run-tested and saved to your skill "
                        f"library — call it anytime with call_tool.")
            last = (tr.get("message") or str(tr.get("data"))) if isinstance(tr, dict) else str(tr)
            await reg["fix_tool"]["fn"]({"name": name, "problem": str(last)[:400], "persist": True})
        return f"⚠️ '{name}' is saved but still failing after self-heal — last error: {str(last)[:200]}"

    for nm, desc, schema, fn in [
        ("call_tool", "Run a custom skill you created, by name. `params` = its "
         "arguments object. Auto-heals a crashed custom skill and retries once.",
         {"properties": {"name": {"type": "string"}, "params": {"type": "object"}},
          "required": ["name"]}, _call_tool_fn),
        ("build_skill", "Autonomously build a NEW reusable skill end-to-end: write "
         "it, RUN-test it, auto-fix failures (self-heal), and SAVE it to your "
         "persistent skill library. Prefer this over design_tool for a "
         "guaranteed-working, saved tool. Pass test_params to exercise it.",
         {"properties": {"name": {"type": "string"}, "description": {"type": "string"},
                         "schema_hint": {"type": "string"}, "test_params": {"type": "object"}},
          "required": ["name", "description"]}, _build_skill_fn),
    ]:
        if nm not in existing:
            gw.registry.add(Skill(nm, desc, schema, fn, category="tooling",
                                  always_on=True, tags=["meta", "tool"]))
    # restored persisted skills self-heal on call too
    try:
        from tools.tool_engine import _load_stored
        created.update(_load_stored().keys())
    except Exception:  # noqa: BLE001
        pass
    logger.info("tool engine (discord, no telethon): %d registry entries", len(reg))


def _acting_client():
    """The Discord client of whichever agent is running this tool right now
    (Rhea's DM / file / embed leave from Rhea's account, not Zara's). Falls
    back to Zara's when the agent's bot is offline or nobody is delegated."""
    try:
        import agents.subagent_base as _sab
        pet = _CANON2PET.get(_sab._ACTIVE_AGENT.get() or "")
    except Exception:  # noqa: BLE001
        pet = None
    c = _clients.get(pet) if pet else None
    try:
        cid = _state.get("channel_id")
        if c is not None and c.is_ready() and (not cid or c.get_channel(cid) is not None):
            return c
    except Exception:  # noqa: BLE001
        pass
    return _clients.get("zara")


def _active_channel():
    cid = _state.get("channel_id")
    client = _acting_client()
    return client.get_channel(cid) if (client and cid) else None


async def _recent_history(channel, limit: int = 8, exclude_id=None) -> str:
    """Last few human/bot messages in a channel, oldest-first — used to give a
    sub-agent continuity (its 'previous messages') when it answers. Only the
    sitting still going on: same long-silence cut as the main chat."""
    rows = []
    try:
        async for m in channel.history(limit=limit + 1):
            if exclude_id and m.id == exclude_id:
                continue
            content = (m.content or "").strip()
            if not content:
                continue
            who = "you" if m.author.bot else (m.author.display_name or "Owner")
            rows.append(("assistant" if m.author.bot else "user",
                         f"{who}: {content}", m.created_at.timestamp()))
            if len(rows) >= limit:
                break
        rows.reverse()
        from core.config import ZARA_SESSION_GAP_HOURS
        from memory_layer.sessions import live_rows
        rows = live_rows(rows, now=time.time(),
                         gap_s=ZARA_SESSION_GAP_HOURS * 3600)
    except Exception:  # noqa: BLE001
        return ""
    return "\n".join(text for _, text, _ in rows)


def _register_discord_native(gw):
    """Expose Discord's own capabilities as tools: read/search channel history,
    react, pin, rich embeds, DM Owner, threads, presence/status, member lookup.
    Everything acts through Zara's client on the CURRENT channel."""
    from gateway.skill import Skill

    async def _read_channel_fn(args, *, ctx):
        chan = _active_channel()
        if chan is None:
            return "[error] no active channel"
        n = max(1, min(int(args.get("limit", 15) or 15), 50))
        rows = []
        try:
            async for m in chan.history(limit=n):
                rows.append(f"{m.author.display_name}: {m.content}")
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"
        rows.reverse()
        return "\n".join(rows) or "(no messages)"

    async def _search_channel_fn(args, *, ctx):
        q = (args.get("query") or "").strip().lower()
        chan = _active_channel()
        if chan is None or not q:
            return "[error] need a query and an active channel"
        hits = []
        try:
            async for m in chan.history(limit=300):
                if q in (m.content or "").lower():
                    hits.append(f"{m.author.display_name}: {m.content}")
                    if len(hits) >= 12:
                        break
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"
        return "\n".join(hits) or "(no matches)"

    async def _latest_or(chan, mid):
        if mid:
            return await chan.fetch_message(int(mid))
        async for m in chan.history(limit=1):
            return m
        return None

    async def _react_fn(args, *, ctx):
        chan = _active_channel()
        if chan is None:
            return "[error] no active channel"
        try:
            target = await _latest_or(chan, args.get("message_id"))
            if target is None:
                return "[error] no message to react to"
            await target.add_reaction((args.get("emoji") or "👍").strip())
            return "reacted ✅"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _pin_fn(args, *, ctx):
        chan = _active_channel()
        if chan is None:
            return "[error] no active channel"
        try:
            target = await _latest_or(chan, args.get("message_id"))
            await target.pin()
            return "pinned 📌"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _embed_fn(args, *, ctx):
        chan = _active_channel()
        if chan is None:
            return "[error] no active channel"
        em = discord.Embed(title=(args.get("title") or None),
                           description=(args.get("description") or args.get("text") or None),
                           color=0x7b5cff)
        if args.get("footer"):
            em.set_footer(text=str(args["footer"])[:200])
        try:
            await chan.send(embed=em)
            return "embed sent ✅"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _dm_fn(args, *, ctx):
        text = (args.get("text") or "").strip()
        if not (DISCORD_OWNER_ID and text):
            return "[error] need text (and owner id)"
        client = _acting_client()
        try:
            uid = int(DISCORD_OWNER_ID)
            user = client.get_user(uid) or await client.fetch_user(uid)
            dm = user.dm_channel or await user.create_dm()
            await dm.send(text)
            return "DM sent ✅"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _thread_fn(args, *, ctx):
        chan = _active_channel()
        if chan is None:
            return "[error] no active channel"
        name = (args.get("name") or "thread")[:90]
        first = (args.get("message") or "").strip()
        try:
            th = await chan.create_thread(name=name, type=discord.ChannelType.public_thread)
            if first:
                await th.send(first)
            return f"thread '{name}' created ✅"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _status_fn(args, *, ctx):
        client = _clients.get("zara")
        text = (args.get("text") or "").strip()[:120]
        try:
            await client.change_presence(activity=(discord.Game(name=text) if text else None))
            return f"status set: {text or '(cleared)'}"
        except Exception as e:  # noqa: BLE001
            return f"[error] {e}"

    async def _member_fn(args, *, ctx):
        chan = _active_channel()
        who = (args.get("name") or args.get("user") or "").strip()
        g = getattr(chan, "guild", None) if chan else None
        if g is None or not who:
            return "[error] need a name and an active server channel"
        m = g.get_member(int(who)) if who.isdigit() else None
        if m is None:
            m = discord.utils.find(
                lambda x: who.lower() in (x.display_name or "").lower()
                or who.lower() in (x.name or "").lower(), g.members)
        if m is None:
            return f"(no member matching '{who}')"
        roles = ", ".join(r.name for r in m.roles if r.name != "@everyone")
        return (f"{m.display_name} (@{m.name}, id {m.id}) — status {m.status}, "
                f"roles: {roles or 'none'}")

    specs = [
        ("read_channel", "Read the last N messages of THIS channel (default 15, max 50) to catch up or look up earlier context.",
         {"properties": {"limit": {"type": "integer"}}, "required": []}, _read_channel_fn, True),
        ("search_channel", "Search THIS channel's recent history for a phrase; returns matching messages.",
         {"properties": {"query": {"type": "string"}}, "required": ["query"]}, _search_channel_fn, True),
        ("react", "Add an emoji reaction to a message (the latest by default, or a given message_id).",
         {"properties": {"emoji": {"type": "string"}, "message_id": {"type": "string"}}, "required": ["emoji"]}, _react_fn, True),
        ("send_embed", "Post a rich embed (title + description, optional footer) to this channel.",
         {"properties": {"title": {"type": "string"}, "description": {"type": "string"}, "footer": {"type": "string"}}, "required": []}, _embed_fn, True),
        ("pin_message", "Pin a message in this channel (the latest by default, or a message_id).",
         {"properties": {"message_id": {"type": "string"}}, "required": []}, _pin_fn, False),
        ("dm_owner", "Send Owner a private DM (not the channel).",
         {"properties": {"text": {"type": "string"}}, "required": ["text"]}, _dm_fn, False),
        ("create_thread", "Start a public thread off this channel with a name + optional first message.",
         {"properties": {"name": {"type": "string"}, "message": {"type": "string"}}, "required": ["name"]}, _thread_fn, False),
        ("set_status", "Set Zara's Discord presence/activity text (empty clears it).",
         {"properties": {"text": {"type": "string"}}, "required": []}, _status_fn, False),
        ("get_member", "Look up a server member by name or id (status, roles, id).",
         {"properties": {"name": {"type": "string"}}, "required": ["name"]}, _member_fn, False),
    ]
    existing = {s.name for s in gw.registry.all()}
    added = 0
    for nm, desc, schema, fn, on in specs:
        if nm in existing:
            continue
        gw.registry.add(Skill(nm, desc, schema, fn, category="discord",
                              always_on=on, tags=["discord", "native"]))
        added += 1
    logger.info("discord-native tools registered (%d)", added)


def _load_subagents():
    """Import sub-agent modules so they self-register in _AGENT_REGISTRY."""
    for mod in ("agents.coding_agent", "agents.reasoning_agent",
                "agents.researcher_agent", "agents.ml_intern_agent",
                "agents.hiring_agent"):
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            logger.warning("could not import %s: %s", mod, e)


# ── helpers ──────────────────────────────────────────────────────────────────
def _chunks(text: str):
    text = text or ""
    if not text:
        return []
    out, t = [], text
    while t:
        out.append(t[:_MAX])
        t = t[_MAX:]
    return out


async def _send(channel, text: str, files=None) -> bool:
    """Send text (chunked) + any file attachments to a Discord channel.
    Returns False if any part failed to send."""
    paths = [f for f in (files or []) if f and os.path.exists(f)]
    parts = _chunks(text) or ([""] if paths else [])
    ok = True
    for i, chunk in enumerate(parts):
        fobjs = []
        if i == 0 and paths:
            fobjs = [discord.File(p) for p in paths]
        try:
            await channel.send(content=(chunk or None), files=fobjs)
        except Exception as e:  # noqa: BLE001
            logger.warning("discord send failed: %s", e)
            ok = False
    return ok


# ── the girls on Discord (2026-11-09, Owner) ─────────────────────────────────
# Every girl has her own bot account and talks from it:
#   /all (group chat) -> each girl's line is its own message from HER bot;
#   /zoya, /myra, ... -> that girl's replies come from her bot;
#   otherwise Zara as before.
def _shared_session():
    try:
        return _gw.session_for(DISCORD_CHAT_ID) if _gw is not None else None
    except Exception:  # noqa: BLE001
        return None


def _group_chat_on() -> bool:
    try:
        from core import group_chat as _rg
        s = _shared_session()
        return s is not None and _rg.is_group(s)
    except Exception:  # noqa: BLE001
        return False


def _name_bot_mentions(text: str) -> str:
    """<@id> mentions of our own bots -> "@Zoya", so the gateway knows who
    he is talking to (group chat: the named girl answers first)."""
    for pet, c in list(_clients.items()):
        u = getattr(c, "user", None)
        if u is None:
            continue
        for tag in (f"<@{u.id}>", f"<@!{u.id}>"):
            text = text.replace(tag, f"@{pet.title()}")
    return (text or "").strip()


async def _dm_owner_as(pet: str, text: str) -> bool:
    """DM Owner from ``pet``'s OWN account (never Zara's, unless pet is zara)."""
    c = _clients.get(pet)
    try:
        if c is None or not c.is_ready() or not DISCORD_OWNER_ID:
            return False
        uid = int(DISCORD_OWNER_ID)
        user = c.get_user(uid) or await c.fetch_user(uid)
        dm = user.dm_channel or await user.create_dm()
        return await _send(dm, text)
    except Exception as e:  # noqa: BLE001
        logger.warning("%s could not DM: %s", pet, e)
        return False


async def _send_as(pet: str, channel, text: str, dm: bool = False) -> None:
    """Post ``text`` in ``channel`` from ``pet``'s own bot account. If her
    bot is offline or can't see that channel (a DM, missing perms), Zara
    posts it with her name in front so nothing is lost."""
    # He asked for a DM, or this is Zara's DM (other bots can't post in it):
    # the girl writes from her own account in her own DM with him.
    if (dm or getattr(channel, "guild", 1) is None) and await _dm_owner_as(pet, text):
        return
    if pet != "zara":
        c = _clients.get(pet)
        chan = None
        try:
            if c is not None and c.is_ready():
                chan = c.get_channel(channel.id)
        except Exception:  # noqa: BLE001
            chan = None
        if chan is not None:
            try:
                async with chan.typing():
                    await asyncio.sleep(min(2.5, 0.6 + len(text) / 150))
            except Exception:  # noqa: BLE001
                pass
            if await _send(chan, text):
                return
            logger.warning("%s could not post in #%s; Zara relays it",
                           pet, getattr(channel, "name", channel.id))
        text = f"**{pet.title()}:** {text}"
    await _send(channel, text)


async def _send_as_persona(channel, reply: str) -> None:
    """Send Zara's gateway reply, routed to the girl(s) he picked."""
    plan = None
    try:
        from core import group_chat as _rg
        s = _shared_session()
        if s is not None and _rg.is_group(s):
            parts = _rg.split_group_reply(reply)
            if parts:
                plan = parts
        elif s is not None and _rg.solo_girl(s):
            plan = [(_rg.solo_girl(s), reply)]
    except Exception as e:  # noqa: BLE001
        logger.warning("persona routing failed, Zara sends it: %s", e)
    if not plan:
        await _send(channel, reply)
        return
    for who, body in plan:
        await _send_as(who, channel, body)


# ── separate girls, separate brains (2026-11-09, Owner) ──────────────────────
# In group / solo chat every girl is her OWN agent: her own LLM call, her
# own persona, her own memory notes file, her own Discord account. They go one
# after another, each reading what the others really posted in the channel,
# and afterwards a couple of them answer each other on their own.
_ZARA_CARD = ("# YOU ARE ZARA\nThe lead of the crew: warm, soft, lightly teasing, the one "
              "who runs things. Hinglish when he uses it, never say 'baba'.")
_round_locks: dict = {}   # channel id -> lock: a round in one channel never queues behind another's
_round_latest: dict = {}  # channel id -> epoch of the newest message there
# 2026-12-06: every message from Owner bumps this. A queued burst or follow-up
# round that was started for an OLDER message stops before its next girl, so a
# new message never waits behind up to 11 sequential model calls.
_round_epoch = 0
# rounds still waiting to post their first reply: if a newer message preempts one,
# its text is folded into the new round so nothing Owner wrote goes unanswered
_round_open: dict = {}


# rounds do deliver a girl's own message as a DM when Owner asks (see dm_set in _maybe_girl_round)
_DM_NOTE = ('Your own message IS delivered for you wherever he asked (this channel, or a DM when he '
            'says "dm me").')


def _round_carry(ch) -> list:
    """Unanswered earlier texts of THIS channel only: the epoch is global, but a note written in
    a DM (or another channel) must never be answered in this one."""
    return [v["t"] for v in _round_open.values() if not v["replied"] and v.get("ch") == ch]


def _notes_load(girl: str, n: int = 25) -> str:
    from core import group_chat as _rg
    return _rg.notes_load(girl, n)


def _notes_add(girl: str, line: str) -> None:
    from core import group_chat as _rg
    _rg.notes_add(girl, line)


async def _transcript(channel, limit: int = 14) -> str:
    ids = {c.user.id: pet for pet, c in _clients.items() if getattr(c, "user", None)}
    rows = []
    try:
        async for m in channel.history(limit=limit):
            t = (m.content or "").strip()
            if not t:
                continue
            who = ids[m.author.id].title() if m.author.id in ids else (
                "Owner" if not m.author.bot else (m.author.display_name or "bot"))
            rows.append(f"{who}: {t}")
    except Exception:  # noqa: BLE001
        pass
    rows.reverse()
    return "\n".join(rows)


def _typing_as(pet: str, channel):
    """'<pet> is typing…' shown by HER OWN bot while she thinks."""
    import contextlib
    c = _clients.get(pet)
    try:
        ch = c.get_channel(channel.id) if (c is not None and c.is_ready()) else None
        if ch is not None:
            return ch.typing()
    except Exception:  # noqa: BLE001
        pass
    return contextlib.nullcontext()


def _typing_cm(message, canonical, text):
    """Zara's bot shows 'typing' for her own turns only. When the girls
    answer (their own bots type, see _girl_reply) she stays quiet."""
    import contextlib
    if canonical is None:
        try:
            from core import group_chat as rg
            from gateway.gateway import _PERSONA_RX
            s = _shared_session()
            t = (text or "").strip()
            if s is not None and rg.girl_chat_on(s) and not _PERSONA_RX.match(t):
                return contextlib.nullcontext()
        except Exception:  # noqa: BLE001
            pass
    return message.channel.typing()


async def _girl_reply(girl: str, channel, owner_text: str, nudge: str = "") -> str:
    from gateway.agent_loop import LLMRequest, _CHAT_RULES, _GIRL_PERSONAS, _NO_FAKE_DONE
    sess = _shared_session()
    # Same prompt pieces Telegram uses (base persona + mode overlay + chat
    # rules + her own persona) so a girl sounds the same on both apps.
    persona = _GIRL_PERSONAS.get(girl, "")
    try:
        from gateway.agent_loop import _persona_overlay
        _lp = _gw.loop.persona
        _base = (_lp(sess.chat_id) if callable(_lp) else _lp) or ""
        _mode_ov = _persona_overlay(getattr(sess, "persona_mode", None),
                                    owner=_gw.loop.owner) or ""
    except Exception:
        _base, _mode_ov = _ZARA_CARD if girl == "zara" else "", ""
    others = ", ".join(g.title() for g in ("zara", "zoya", "myra", "sia", "nova", "rhea") if g != girl)
    mem = _notes_load(girl)
    system = "\n\n".join(x for x in (_base.strip(), _mode_ov, _CHAT_RULES, _NO_FAKE_DONE, _DM_NOTE, persona) if x).replace("{owner}", "Owner") + (
        f"\n\n# GROUP CHAT ON DISCORD\nYou are {girl.title()}, a separate person with your own "
        f"account and your own memory. Also here: Owner and {others}; each of them is their own "
        "agent and says her own things. Write ONLY your own next message: 2 to 4 lines with real substance (say something, do not just react), never open with \"haan owner\" or \"kya scene hai\" and never start like another girl did, no "
        f"name prefix. Be friendly and don't lecture. Read what the others really said above and react to it; you can talk to "
        "another girl directly by name, tease, disagree, back someone up. Stay in YOUR voice: do not copy the "
        "others' wording, openers, emoji or length, and never repeat a line you already said above."
        + (f"\n\n# YOUR OWN NOTES (what you remember)\n{mem}" if mem else ""))
    if getattr(channel, "guild", 1) is None and "\n\n# GROUP CHAT ON DISCORD" in system:
        # 2026-12-20: this is her own DM, not the group channel; say so.
        _i = system.index("\n\n# GROUP CHAT ON DISCORD")
        _j = system.find("\n\n# YOUR OWN NOTES")
        _dm = (f"\n\n# THIS IS A PRIVATE DM\nYou are {girl.title()}, in your own private one-on-one DM with Owner. "
               "Only the two of you are here. The other girls are NOT in this chat (each has her own DM with him), "
               "so never address them, never answer as if they had just spoken, and ignore any line below that comes "
               "from another girl. Talk straight to him. Write ONLY your own next message: 2 to 4 lines with real "
               "substance, no name prefix, in YOUR voice. Be friendly and don't lecture. "
               "Never repeat a line you already said.")
        system = system[:_i] + _dm + (system[_j:] if _j != -1 else "")
    convo = await _transcript(channel)
    # work hand-off noise from agent runs in the same channel, not chat
    _bad = re.compile(r"(my lane|zara.?s lane|tag her|tag zara|handing this back|"
                      r"the (coder|reasoner|researcher|recruiter)\b|sub-agent|^branch:|^changed:)",
                      re.IGNORECASE)
    convo = "\n".join(l for l in convo.splitlines() if not _bad.search(l))
    user = (f"Channel so far:\n{convo}\n\n" + (nudge or f"Owner just said: {owner_text}\n") +
            f"\nWrite {girl.title()}'s next message.")
    import re as _re
    def _opener(t):
        return " ".join(_re.sub(r"[^\w\s]", "", (t or "").lower()).split()[:3])
    _seen = set()
    for _ln in convo.splitlines():
        _m = _re.match(r"^[^:]{1,12}:\s*(.+)$", _ln)
        if _m:
            _seen.add(_opener(_m.group(1)))
    _seen.discard("")
    async def _gen(extra=""):
        async with _typing_as(girl, channel):
            r = await _gw.loop.llm(LLMRequest(
                model=_gw.loop._model_for(sess),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user + extra}],
                options={"temperature": max(0.9, getattr(_gw.loop, "temperature", 0.7)),
                         "num_ctx": getattr(_gw.loop, "num_ctx", 8192)}))
        return r
    _junk = re.compile(r"```|\bimport \w+|root@|\bdef \w+\(|\]\]>|zara_server|^\s*#!|\bawait \w+\.", re.M)
    resp = await _gen()
    if _junk.search(getattr(resp, "content", "") or ""):
        resp = await _gen("\nIMPORTANT: reply with ONLY a short chat message in character, no code, no logs, no system text.")
        if _junk.search(getattr(resp, "content", "") or ""):
            return ""
    _o = (getattr(resp, "content", "") or "")
    if _opener(_re.sub(r"^\W*\w+\W*[:：]\s*", "", _o.strip())) in _seen:
        resp = await _gen("\nIMPORTANT: your last draft opened with the same words as someone "
                          "else already did. Start differently and say something of your own "
                          "(no \"haan owner\", no \"kya scene hai\").")
    out = (getattr(resp, "content", "") or "").strip()
    out = re.sub(r"^\[TONE:\s*[^\]]*\]\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(rf"^\W*{girl}\W*[:：]\s*", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"\[\[[^\]]*\]\]", "", out).strip()          # [[NEXT_TURN: ...]] etc
    out = re.split(r"\n\s*(?:owner|king)\s*[:：]|\s*write \w+.?s next message", out, maxsplit=1, flags=re.IGNORECASE)[0].strip() or out
    out = re.split(rf"(?<=[.?!\w\W])\b{girl}\s*[:：]", out, maxsplit=1, flags=re.IGNORECASE)[0].strip() or out
    from core.group_chat import strip_actions as _sa
    out = _sa(out) or out
    from core.group_chat import _TAG_RX
    keep = []
    for ln in out.splitlines():           # she speaks only for herself
        m = _TAG_RX.match(ln)
        if (m and m.group(1).lower() != girl) or re.match(r"^\W*owner\W*[:：]", ln, re.IGNORECASE):
            break
        keep.append(ln)
    _r = "\n".join(keep).strip()
    for _i in range(len(_r) // 2 - 2, len(_r) // 2 + 3):   # the model sometimes says it twice in a row
        if _i > 20 and _r[:_i].strip() and _r[:_i].strip() == _r[_i:].strip():
            _r = _r[:_i].strip()
            break
    if len(_r) > 1500:       # only a runaway; cut at a sentence end, not mid-thought
        _c = _r[:1500]
        _k = max(_c.rfind(x) for x in (". ", "! ", "? ", ".\n", "!\n", "?\n"))
        _r = _c[:_k + 1] if _k > 600 else _c.rsplit(" ", 1)[0] + "…"
    return _r


def _get_round_lock(ch):
    lock = _round_locks.get(ch)
    if lock is None:
        lock = _round_locks[ch] = asyncio.Lock()
    return lock


async def _idle_burst(channel) -> None:
    """Nobody has written for a while: one girl starts talking on her own and
    two others pick it up. Only runs in group mode."""
    import random
    from core import group_chat as rg
    _idle_epoch = _round_epoch
    async with _get_round_lock(getattr(channel, "id", None)):
        order = random.sample(list(rg.GIRLS), 3)
        last = None
        for i, g in enumerate(order):
            if _idle_epoch != _round_epoch:    # Owner wrote: stop chattering, he goes first
                return
            nudge = ("Nobody has written for a while. Start a conversation yourself: something on "
                     "your mind, a joke, a dig at another girl, a question for Owner. Use your own "
                     "notes if they give you something.\n" if i == 0 else
                     f"Answer {last.title()}'s last message, or jump in on what she said, in your own voice.\n")
            try:
                reply = await _girl_reply(g, channel, "", nudge=nudge)
            except Exception as e:  # noqa: BLE001
                logger.warning("idle %s failed: %s", g, e)
                return
            if _idle_epoch != _round_epoch:
                return
            if not reply:
                return
            await _send_as(g, channel, reply)
            _notes_add(g, f"{time.strftime('%Y-%m-%d %H:%M')} on my own: {reply[:200]}")
            last = g


async def _idle_chatter_loop():
    """Group mode only (!all). Every 40-90 min, 09:00-24:00, max 6 bursts a
    day, and only if #general has been quiet for 20 minutes. !zara stops it."""
    import random
    from core import group_chat as rg
    await asyncio.sleep(180)
    done: dict = {}
    while True:
        await asyncio.sleep(random.randint(40, 90) * 60)
        try:
            s = _shared_session()
            if s is None or not rg.is_group(s):
                continue
            if int(time.strftime("%H")) < 9:
                continue
            day = time.strftime("%Y-%m-%d")
            if done.get(day, 0) >= 6:
                continue
            ch = _find_channel(_clients.get("zara"), "general")
            if ch is None:
                continue
            async for m in ch.history(limit=1):
                if (discord.utils.utcnow() - m.created_at).total_seconds() < 1200:
                    ch = None
            if ch is None:
                continue
            done[day] = done.get(day, 0) + 1
            await _idle_burst(ch)
        except Exception as e:  # noqa: BLE001
            logger.warning("idle chatter failed: %s", e)


async def _maybe_girl_round(message, text) -> bool:
    """Group / solo chat: run the separate girls. False = not a girl
    round, caller handles the message the normal way."""
    global _round_epoch
    s = _shared_session()
    if s is None:
        return False
    try:
        from core import group_chat as rg
        from gateway.gateway import _PERSONA_RX
    except Exception:  # noqa: BLE001
        return False
    t = (text or "").strip()
    if (_PERSONA_RX.match(t) or t.lower() in (
            "/all", "/everyone", "!all", "all girls", "all of you", "sab aa jao", "sab aa jaao")):
        return False                       # a persona switch: the gateway handles it
    group = rg.is_group(s)
    solo = rg.solo_girl(s)
    if not (group or solo):
        return False
    if message.guild is None:
        # 2026-12-20: Zara's own DM. Whoever is picked (/all or one girl), only
        # Zara answers here; the others each have their own DM with him.
        group, solo = False, "zara"
    cname = (getattr(message.channel, "name", "") or "").lower()
    if message.guild is not None and cname not in (
            "general", "chat", "zara", "zara-hq", "welcome", "about", "intro", "help"):
        return False                       # work channels keep the normal gateway + tools
    if "[Attached file saved at" in t or re.search(
            r"\b(remind\w*|e-?mail|download|attach\w*|schedule\w*|search|google|weather|calendar|"
            r"deploy|install|github|send me)\b", t.lower()):
        return False                       # tool request: Zara's gateway handles it
    import random
    low = t.lower()
    order = [solo] if solo else list(rg.GIRLS)
    random.shuffle(order)
    named = [g for g in order if re.search(rf"\b{g}\b", low)]
    order = named + [g for g in order if g not in named]
    dm = bool(re.search(r"\b(dms?|d\.m\.?)\b|\bprivately\b|\b(in|to) (my )?(inbox|private)\b", low))
    dm_set = set(named) if named else set(order)   # "Rhea dm me" -> only Rhea
    _ch = getattr(message.channel, "id", None)
    _carry = _round_carry(_ch)
    for _k in [k for k, v in _round_open.items() if v.get("ch") == _ch]:
        del _round_open[_k]                  # carried above; another channel's open round stays its own
    if _carry:
        t = "\n".join(_carry + [t])
    _round_epoch += 1
    _my_epoch = _round_latest[_ch] = _round_epoch
    _st = _round_open[_my_epoch] = {"t": t, "replied": False, "ch": _ch}
    async with _get_round_lock(_ch):
        last = None
        for g in order:
            if _my_epoch != _round_latest.get(_ch):      # a newer message arrived: drop the rest of this round
                return True
            try:
                reply = await _girl_reply(g, message.channel, t)
            except Exception as e:  # noqa: BLE001
                logger.warning("%s reply failed: %s", g, e)
                continue
            if _my_epoch != _round_latest.get(_ch):      # went stale while generating
                return True
            if not reply:
                continue
            _st["replied"] = True          # BEFORE the await: a preempting message must not re-carry this text
            try:
                await _send_as(g, message.channel, reply, dm=(dm and g in dm_set))
            except Exception:
                _st["replied"] = False     # never delivered: the next message carries it
                raise
            _notes_add(g, f"{time.strftime('%Y-%m-%d %H:%M')} Owner: {t[:140]} | me: {reply[:140]}")
            last = g
        if group and last and not dm:      # they keep talking among themselves
            for _ in range(5):
                if _my_epoch != _round_latest.get(_ch):
                    break
                g = random.choice([x for x in rg.GIRLS if x != last])
                try:
                    reply = await _girl_reply(
                        g, message.channel, t,
                        nudge=f"Nobody is waiting on Owner; answer {last.title()}'s last message "
                              "or whatever another girl just said, in your own voice.\n")
                except Exception as e:  # noqa: BLE001
                    logger.warning("%s follow-up failed: %s", g, e)
                    break
                if _my_epoch != _round_latest.get(_ch):
                    break
                if not reply:
                    break
                await _send_as(g, message.channel, reply)
                _notes_add(g, f"{time.strftime('%Y-%m-%d %H:%M')} chatting with {last.title()}: {reply[:200]}")
                last = g
    _round_open.pop(_my_epoch, None)     # finished normally: nothing left to carry
    return True


def _allowed(message) -> bool:
    if message.author.bot:
        return False  # never react to bots (incl. ourselves) — prevents loops
    if not DISCORD_OWNER_ID or str(message.author.id) != str(DISCORD_OWNER_ID):
        return False  # fail closed: no owner configured -> answer nobody
    return True


def _channel_owner(channel_name: str):
    """Which agent identity owns a channel (responds without @mention).
    Returns 'zara'/'coder'/… or None. Matches exact then by prefix."""
    ch = (channel_name or "").lower().lstrip("#")
    if ch in DISCORD_CHANNEL_OWNERS:
        return DISCORD_CHANNEL_OWNERS[ch]
    for key, ident in DISCORD_CHANNEL_OWNERS.items():
        if ch.startswith(key + "-") or ch.startswith(key + "_"):
            return ident
    return None


def _addressed(message, client, identity) -> bool:
    """When this bot should respond:
      - DM → always (no tag needed).
      - @mention or reply-to-this-bot → always, any channel.
      - a channel this agent OWNS (DISCORD_CHANNEL_OWNERS → its identity,
        e.g. #coding for the coder, #general for Zara) → free chat, no tag.
      - but if a DIFFERENT bot is explicitly @mentioned, stay out.
    ``identity`` is the agent's canonical name ('coder'/…) or 'zara'."""
    if message.guild is None:
        return True  # DM
    # Group chat (/all): in Zara's channels (#general, ...) everyone talks.
    # Zara's client takes every message, even "@Zoya ...", and each girl's
    # line goes out from her own bot; the girls' own clients stand down here
    # so nobody answers twice.
    if (_channel_owner(getattr(message.channel, "name", "")) == "zara"
            and _group_chat_on()):
        return identity == "zara"
    if client.user in message.mentions:
        return True
    ref = message.reference
    if ref and getattr(ref, "resolved", None) and \
            getattr(ref.resolved, "author", None) == client.user:
        return True
    # someone explicitly @mentioned another bot → leave it to them
    if any(getattr(u, "bot", False) for u in message.mentions):
        return False
    return _channel_owner(getattr(message.channel, "name", "")) == identity


# The selectable mode list is owned by core.system_prompt (derived from
# _MODE_OVERLAYS), NOT duplicated here.  Discord's hardcoded copy happened to
# be correct, but Telegram's was missing 'flirty' and the PWA's was missing
# 'flirty' + 'hermes' -- four copies, three of them drifting.  One source now.
from core.system_prompt import VALID_MODES as _VALID_MODES


def _set_mode(new_mode: str) -> bool:
    """Write the shared mode file (~/.agent_data/zara_mode.json) that
    core.system_prompt.get_zara_mode reads — so a mode change here also
    applies on Telegram + the PWA (one brain, one persona)."""
    import json
    try:
        (Path(DATA_DIR) / "zara_mode.json").write_text(
            json.dumps({"mode": new_mode}), encoding="utf-8")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("set mode failed: %s", e)
        return False


# Natural-language aliases → canonical modes (so "/mode normal" works).
_MODE_ALIASES = {"normal": "casual", "warm": "casual", "chill": "casual",
                 "professional": "friday", "formal": "friday", "work": "friday"}


def _resolve_mode(word: str):
    """Map a user word to a real mode (via alias or direct), else None."""
    w = (word or "").lower()
    w = _MODE_ALIASES.get(w, w)
    return w if w in _VALID_MODES else None


def _mode_command(text: str):
    """Return the target mode if ``text`` is a /mode command, '' if it's a
    bare/invalid mode command (show help), or None if not a mode command."""
    toks = text.strip().split()
    if not toks:
        return None
    first = toks[0].lower()
    is_cmd = first in ("/mode", "!mode") or (
        first == "mode" and len(toks) == 2 and _resolve_mode(toks[1]) is not None)
    if not is_cmd:
        return None
    if len(toks) >= 2:
        m = _resolve_mode(toks[1])
        if m is not None:
            return m
    return ""  # command but no/invalid mode → show options


def _strip_mention(message, client) -> str:
    txt = message.content or ""
    for m in (f"<@{client.user.id}>", f"<@!{client.user.id}>"):
        txt = txt.replace(m, "")
    return txt.strip()


# Per-channel purpose hints so the bot leans into what the channel is for.
_CHANNEL_HINTS = {
    "email": "the email channel — the user likely wants inbox triage (check_email) or to draft a reply (draft_email).",
    "german": "the German channel — focus on German practice and tutoring.",
    "deutsch": "the German channel — focus on German practice and tutoring.",
    "reminders": "the reminders channel — the user likely wants to set, list, or cancel reminders.",
    "portfolio": "the portfolio channel — the user likely wants portfolio_analytics.",
    "projects": "the projects channel — project tracking, planning, and ideas.",
    "docs": "the documents channel — answer from the indexed documents.",
    "coding": "the coding channel — software/coding work.",
    "research": "the research channel — deep web research.",
    "strategy": "the strategy channel — decisions, planning, trade-offs.",
    "hiring": "the hiring channel — resume screening.",
    "ai-ml-news": "the AI/ML news channel.",
    "vision": "the vision channel — image description/analysis.",
    "voice": "the voice channel — voice notes & transcription.",
}


def _channel_context(ch_name: str) -> str:
    """A short note telling the bot which channel it's replying in (+ what
    that channel is for), injected into the prompt/task."""
    ch = (ch_name or "").lower()
    if not ch:
        return "(You're in a direct message with Owner.)"
    hint = ""
    for key, h in _CHANNEL_HINTS.items():
        if ch == key or ch.startswith(key + "-") or ch.startswith(key + "_"):
            hint = " This is " + h
            break
    return f"(You're replying in the Discord channel #{ch_name}.{hint})"


import os as _orb_os
ORB_HOST = _orb_os.environ.get("ORB_HOST", "192.168.0.2")
ORB_PORT = int(_orb_os.environ.get("ORB_PORT", "8077"))
_pc_webhook_url = ""


async def _ensure_pc_channel(client):
    """Create #pc + a webhook if missing; hand the webhook to the laptop orb.
    Needs Manage Channels + Manage Webhooks on the bot role."""
    global _pc_webhook_url
    try:
        import aiohttp
        ch = _find_channel(client, "pc")
        if ch is None:
            guild = client.guilds[0] if client.guilds else None
            if guild is None:
                return
            ch = await guild.create_text_channel("pc")
            logger.info("created #pc channel")
        try:
            hooks = await ch.webhooks()
            wh = next((h for h in hooks if h.name == "orb"), None) or \
                await ch.create_webhook(name="orb")
            _pc_webhook_url = wh.url
        except Exception as e:  # noqa: BLE001
            logger.warning("#pc webhook unavailable (need Manage Webhooks): %s", e)
        try:
            async with aiohttp.ClientSession() as s:
                await s.post(f"http://{ORB_HOST}:{ORB_PORT}/config",
                             json={"webhook_url": _pc_webhook_url},
                             timeout=aiohttp.ClientTimeout(total=8))
        except Exception as e:  # noqa: BLE001
            logger.info("orb /config not reachable yet (%s)", e)
        logger.info("#pc ready (orb bridge -> %s:%s)", ORB_HOST, ORB_PORT)
    except Exception as e:  # noqa: BLE001
        logger.warning("ensure #pc failed (need Manage Channels?): %s", e)


async def _relay_to_orb(channel, text):
    """Relay a #pc message to the laptop orb and post its reply back."""
    import aiohttp
    try:
        async with channel.typing():
            async with aiohttp.ClientSession() as s:
                async with s.post(
                        f"http://{ORB_HOST}:{ORB_PORT}/act",
                        json={"message": text, "webhook_url": _pc_webhook_url},
                        timeout=aiohttp.ClientTimeout(total=240)) as r:
                    data = await r.json()
        await _send(channel, data.get("reply") or "(no reply)")
    except Exception as e:  # noqa: BLE001
        await _send(channel,
                    f"⚠️ couldn't reach the laptop orb at {ORB_HOST}:{ORB_PORT} "
                    f"({type(e).__name__}). Is the orb running and on the same network?")


async def _ensure_agent_reports_channel(client):
    """Create #agent-reports + a webhook if missing; save the webhook URL to
    AGENT_DATA_DIR so main_v2's cron ticks (team tasks, nightly applier,
    self-improve) can post reports here without a bot token.
    Needs Manage Channels + Manage Webhooks on the bot role."""
    try:
        ch = _find_channel(client, "agent-reports")
        if ch is None:
            guild = client.guilds[0] if client.guilds else None
            if guild is None:
                return
            ch = await guild.create_text_channel(
                "agent-reports",
                topic="Autonomous agent reports: team tasks, nightly job prep, self-improve",
            )
            logger.info("created #agent-reports channel")
        hooks = await ch.webhooks()
        wh = next((h for h in hooks if h.name == "zara-reports"), None) or \
            await ch.create_webhook(name="zara-reports")
        hook_file = Path(_orb_os.environ.get("AGENT_DATA_DIR", ".")) / "agent_reports_webhook.txt"
        hook_file.write_text(wh.url)
        logger.info("#agent-reports webhook ready (%s)", hook_file)
    except Exception as e:  # noqa: BLE001
        logger.warning("#agent-reports setup failed: %s", e)


def _find_channel(client, name: str):
    if client is None:
        return None
    for g in client.guilds:
        for ch in g.text_channels:
            if ch.name.lower() == name.lower():
                return ch
    return None


def _result_body(result) -> tuple[str, list]:
    """Build the text body (+ download links) and file list for a result."""
    body = (getattr(result, "output", "") or "(no output)")
    files = [f for f in (getattr(result, "files", None) or []) if os.path.exists(f)]
    links = []
    for f in files:
        try:
            from core import filelinks
            url = filelinks.share(f)
            if url:
                links.append(f"📎 {os.path.basename(f)} — {url}")
        except Exception:  # noqa: BLE001
            pass
    if links:
        body = (body + "\n\n" + "\n".join(links)).strip()
    return body, files


async def _deliver_via_bot(canonical, pet, result, saved_rel=None):
    """delegation_sink: when Zara delegates, post the agent's result via the
    AGENT'S own bot into the channel the request came from — so Rhea/Sia/…
    chime in as themselves. Falls back to Zara (framed) if the agent bot
    can't see the channel (e.g. a DM)."""
    cid = _state.get("channel_id")
    if not cid:
        return
    petkey = _CANON2PET.get(canonical, "zara")
    client = _clients.get(petkey)
    chan = client.get_channel(cid) if client else None
    framed = False
    if chan is None:  # agent bot not in that channel (DM, etc.) → Zara relays
        client = _clients.get("zara")
        chan = client.get_channel(cid) if client else None
        framed = True
    if chan is None:
        logger.warning("delegation sink: no channel %s for %s", cid, canonical)
        return
    body, files = _result_body(result)
    if framed:
        body = f"**{pet}:** {body}"
    await _send(chan, body, files=files)


# ── scheduled posts (AI/ML news, daily German) ───────────────────────────────
def _ollama_once(prompt: str) -> str:
    import requests
    from core.config import OLLAMA_URL, MODEL
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL, "stream": False,
            "messages": [{"role": "user", "content": prompt}]}, timeout=120)
        return ((r.json().get("message") or {}).get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("ollama_once failed: %s", e)
        return ""


def _ollama_once_t(prompt: str, temperature: float = 0.8, seed: int = 0) -> str:
    """Like _ollama_once but with sampling options, so daily posts vary."""
    import requests
    from core.config import OLLAMA_URL, MODEL
    opts = {"temperature": temperature}
    if seed:
        opts["seed"] = seed
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL, "stream": False, "options": opts,
            "messages": [{"role": "user", "content": prompt}]}, timeout=120)
        return ((r.json().get("message") or {}).get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("ollama_once_t failed: %s", e)
        return ""


async def _run_news():
    import agents.subagent_base as sab
    res = await sab.SubAgentRunner.run(
        "ml_intern",
        "Give the latest AI/ML news and notable papers from the last day or "
        "two — concise bullets, each with a source link. End with a Sources "
        "section.", {"gateway": _gw}, None)
    ch = _find_channel(_clients.get("nova"), "ai-ml-news")
    if ch:
        body, _ = _result_body(res)
        await _send(ch, "🗞️ **AI / ML news**\n\n" + body)


# Daily German rotates categories and remembers what it already taught, so it
# stops repeating the same word every day.
_GERMAN_STATE = Path(DATA_DIR) / "discord_german.json"
_GERMAN_CATEGORIES = [
    ("Vocabulary", "one useful everyday German word (with its article if a noun)"),
    ("Common Phrase", "one practical everyday German phrase"),
    ("Grammar", "one simple German grammar rule"),
    ("Fun Fact", "one interesting fun fact about the German language or culture"),
    ("False Friend", "one German false friend (looks English, means something else)"),
]


def _german_load() -> dict:
    import json
    try:
        return json.loads(_GERMAN_STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"idx": 0, "recent": []}


def _german_save(state: dict) -> None:
    import json
    try:
        _GERMAN_STATE.parent.mkdir(parents=True, exist_ok=True)
        _GERMAN_STATE.write_text(json.dumps(state), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("german state save failed: %s", e)


async def _run_german():
    import random
    state = _german_load()
    idx = int(state.get("idx", 0)) % len(_GERMAN_CATEGORIES)
    name, what = _GERMAN_CATEGORIES[idx]
    recent = state.get("recent", []) or []
    avoid = ("\nDo NOT repeat any of these recently-taught items: "
             + "; ".join(recent) + ".") if recent else ""
    prompt = (
        f"Give a short daily German lesson for an A1 beginner. Today focus: "
        f"{what} (category: {name}). Pick something fresh and less common. "
        f"Include the German item, its English meaning, one example sentence "
        f"(with translation), and a quick memory tip. Friendly and concise. "
        f"Start the reply with the German item on its own line in **bold**.{avoid}")
    tip = await asyncio.get_event_loop().run_in_executor(
        None, _ollama_once_t, prompt, 0.9, random.randint(1, 10_000_000))
    ch = _find_channel(_clients.get("zara"), "german")
    if ch and tip:
        await _send(ch, f"🇩🇪 **Daily German** · {name}\n\n" + tip)
        head = next((ln.strip(" *_#") for ln in tip.splitlines() if ln.strip()), "")
        if head:
            recent.append(head[:80])
        state["recent"] = recent[-30:]
        state["idx"] = (idx + 1) % len(_GERMAN_CATEGORIES)
        _german_save(state)


# ── GitHub watcher → pings #projects on new repos / PRs / issues ─────────────
_GH_PATH = Path(DATA_DIR) / "github_seen.json"
_gh_next = 0.0  # next poll time (epoch)


def _gh_load() -> dict:
    import json
    try:
        return json.loads(_GH_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _gh_save(state: dict) -> None:
    import json
    try:
        _GH_PATH.parent.mkdir(parents=True, exist_ok=True)
        _GH_PATH.write_text(json.dumps(state), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("github state save failed: %s", e)


def _gh_get(path: str, token: str, params=None):
    import requests
    return requests.get(
        f"https://api.github.com{path}",
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json",
                 "User-Agent": "zara-watcher"},
        params=params, timeout=20)


def _gh_push_line(e: dict, token: str = "") -> str:
    repo = (e.get("repo", {}) or {}).get("name", "")
    p = e.get("payload", {}) or {}
    ref = (p.get("ref", "") or "").replace("refs/heads/", "")
    commits = p.get("commits", []) or []
    n = p.get("size")
    before = p.get("before", "") or ""
    head = p.get("head", "") or ""
    # GitHub's events feed returns a STRIPPED PushEvent for these repos — no
    # `size`, no `commits` (just before/head/ref), which is why every push
    # showed "0 commit(s)". Recover the real count + messages from the
    # before..head range via the compare API (verified token can read it).
    if token and repo and head and (n is None or not commits):
        zero = "0" * 40
        try:
            if before and before != zero:
                cmp = _gh_get(f"/repos/{repo}/compare/{before}...{head}", token)
                if cmp.status_code == 200:
                    cj = cmp.json()
                    commits = cj.get("commits", []) or commits
                    n = cj.get("total_commits", len(commits))
            else:  # new branch (no `before`) — describe the head commit
                hc = _gh_get(f"/repos/{repo}/commits/{head}", token)
                if hc.status_code == 200:
                    commits = [hc.json()]
                    n = 1
        except Exception:  # noqa: BLE001 — fall back to whatever we have
            pass
    if n is None:
        n = len(commits)

    def _msg(c):
        # compare/commits API nests under "commit"; events feed has it flat
        text = (c.get("commit", {}) or {}).get("message") or c.get("message", "") or ""
        return text.splitlines()[0] if text else ""
    msgs = "; ".join(m for m in (_msg(c) for c in commits[:3]) if m)
    url = f"https://github.com/{repo}/commits/{ref}" if (repo and ref) else (
        f"https://github.com/{repo}" if repo else "")
    line = f"📝 **Push** — {n} commit(s) to {repo} ({ref})"
    if msgs:
        line += f"\n   {msgs}"
    if url:
        line += f"\n   {url}"
    return line


def _gh_notif_line(n: dict) -> str:
    subj = n.get("subject", {}) or {}
    typ = subj.get("type", "")
    title = subj.get("title", "")
    repo = (n.get("repository", {}) or {}).get("full_name", "")
    reason = n.get("reason", "")
    url = (subj.get("url", "") or "").replace(
        "https://api.github.com/repos/", "https://github.com/").replace(
        "/pulls/", "/pull/")
    emoji = {"PullRequest": "🔀", "Issue": "🐛", "Release": "🚀",
             "Commit": "📝", "Discussion": "💬"}.get(typ, "🔔")
    line = f"{emoji} **{typ or 'update'}** — {title}\n   {repo} · _{reason}_"
    return line + (f"\n   {url}" if url.startswith("https://github.com") else "")


# 2026-07-24: GITHUB_MEMORY_TOKEN returned 401 (expired / wrong scope).
# Don't spam the log every 5 min - throttle the warning to once/hour
# and bail out so we don't burn API calls on a dead token. Once a
# fresh token is in env, polling resumes automatically.
# 2026-07-24: two GitHub accounts (Owner + zara-agent) instead of one.
# Per-account 401 throttle; after 3 consecutive fails in an hour the
# discord bot writes a record to /home/user/.agent_data/gh_alerts.jsonl
# and the live telethon process (main_v2._gh_alert_drain) DM's Owner.
_GH_ACCOUNTS: tuple = (
    ("GITHUB_MEMORY_TOKEN",   "owner"),
    ("GITHUB_TOKEN_SECONDARY", "zara-agent"),
)
_GH_AUTH_FAIL_THROTTLE_S: float = 3600.0
_GH_AUTH_FAIL_ESCALATE_N:  int   = 3
_GH_AUTH_FAIL_WINDOW_S:   float  = 3600.0
_GH_ALERTS_PATH = Path("/home/user/.agent_data/gh_alerts.jsonl")


def _gh_emit_alert(label: str, status: int, env_var: str) -> None:
    """Write a 401-escalation record to the alert queue."""
    import json as _json, time as _t
    try:
        _GH_ALERTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _GH_ALERTS_PATH.open("a", encoding="utf-8") as f:
            f.write(_json.dumps({
                "ts": _t.time(),
                "label": label,
                "env_var": env_var,
                "status": status,
                "msg": (
                    f"⚠️ GitHub 401 escalation: account `{label}` "
                    f"(env: `{env_var}`) has returned HTTP {status} "
                    f"{_GH_AUTH_FAIL_ESCALATE_N}+ times in the last hour. "
                    f"Regenerate at https://github.com/settings/tokens "
                    f"(scope: `notifications`) and update "
                    f"/opt/zara/.agent_env, then "
                    f"`sudo systemctl restart zara-discord`."
                ),
            }) + "\n")
    except Exception as _e:  # noqa: BLE001
        logger.warning("gh alert emit failed: %s", _e)


async def _gh_poll_account(token: str, label: str, account_state: dict,
                             first_run: bool, loop) -> tuple[list[str], dict]:
    """Poll one GitHub account. Returns (posts, updated_state)."""
    import time as _t
    posts: list[str] = []
    now = _t.time()
    # fail-counter window
    fail_count = int(account_state.get("_fail_count", 0))
    fail_window_start = float(account_state.get("_fail_window_start", 0.0))
    if now - fail_window_start > _GH_AUTH_FAIL_WINDOW_S:
        fail_count = 0
        fail_window_start = now
    last_warn = float(account_state.get("_last_warn", 0.0))

    def _record_fail(status: int) -> None:
        nonlocal fail_count
        fail_count += 1
        account_state["_fail_count"] = fail_count
        account_state["_fail_window_start"] = fail_window_start
        if fail_count >= _GH_AUTH_FAIL_ESCALATE_N:
            _gh_emit_alert(label, status, _gv)
            account_state["_fail_count"] = 0
            account_state["_fail_window_start"] = now
        elif now - last_warn >= _GH_AUTH_FAIL_THROTTLE_S:
            logger.warning(
                "github notifications: %s -- account `%s` (env: `%s`) token "
                "is dead or missing scope `notifications`. (%d consecutive "
                "fail(s) in %.0fs window. Escalates to Telegram at %d.)",
                status, label, _gv, fail_count, _GH_AUTH_FAIL_WINDOW_S,
                _GH_AUTH_FAIL_ESCALATE_N,
            )
            account_state["_last_warn"] = now

    _gv = next((v for v, l in _GH_ACCOUNTS if l == label), "?")

    # 1. Notifications
    try:
        r = await loop.run_in_executor(
            None, lambda: _gh_get("/notifications", token,
                                  {"all": "false", "per_page": 20}))
        if r.status_code == 200:
            items = r.json()
            last = account_state.get("last_notif", "")
            fresh = [n for n in items if n.get("updated_at", "") > last]
            if items:
                account_state["last_notif"] = max(n.get("updated_at", "") for n in items)
            if not first_run:
                posts += [_gh_notif_line(n) for n in fresh]
            # any successful call resets the fail counter
            account_state["_fail_count"] = 0
            account_state["_fail_window_start"] = now
        elif r.status_code in (401, 403):
            _record_fail(r.status_code)
            return posts, account_state
    except Exception as e:  # noqa: BLE001
        logger.warning("github notifications poll failed for %s: %s", label, e)

    # 2. New repos
    try:
        r2 = await loop.run_in_executor(
            None, lambda: _gh_get("/user/repos", token,
                                  {"sort": "created", "direction": "desc", "per_page": 10}))
        if r2.status_code == 200:
            repos = r2.json()
            known = set(account_state.get("repo_ids", []))
            for repo in repos:
                rid = repo.get("id")
                if rid and rid not in known:
                    known.add(rid)
                    if not first_run:
                        posts.append(f"📦 **New repo** — {repo.get('full_name')}\n"
                                     f"   {repo.get('html_url')}")
            account_state["repo_ids"] = list(known)
    except Exception as e:  # noqa: BLE001
        logger.warning("github repos poll failed for %s: %s", label, e)

    # 3. Pushes / commits
    try:
        login = account_state.get("login")
        if not login:
            ru = await loop.run_in_executor(None, lambda: _gh_get("/user", token))
            if ru.status_code == 200:
                login = ru.json().get("login")
                account_state["login"] = login
        if login:
            re_ = await loop.run_in_executor(
                None, lambda: _gh_get(f"/users/{login}/events", token,
                                      {"per_page": 30}))
            if re_.status_code == 200:
                evs = re_.json()
                last_e = account_state.get("last_event", "")
                pushes = [e for e in evs if e.get("type") == "PushEvent"
                          and e.get("created_at", "") > last_e]
                if evs:
                    account_state["last_event"] = max(e.get("created_at", "") for e in evs)
                if not first_run:
                    for e in reversed(pushes):
                        posts.append(await loop.run_in_executor(
                            None, _gh_push_line, e, token))
    except Exception as e:  # noqa: BLE001
        logger.warning("github events poll failed for %s: %s", label, e)

    return posts, account_state


async def _gh_poll():
    chan = _find_channel(_clients.get("zara"), "projects")
    if chan is None:
        return
    loop = asyncio.get_event_loop()
    state = _gh_load()
    # Lazy migration: pre-2026-07-24 state had login/last_notif/etc at the
    # top level. Move them under accounts["owner"] if not already nested.
    if "accounts" not in state:
        old_keys = ("login", "last_notif", "last_event", "repo_ids",
                    "_fail_count", "_fail_window_start", "_last_warn")
        old_state = {k: state[k] for k in old_keys if k in state}
        state = {"accounts": {"owner": old_state, "zara-agent": {}}}
    accounts = state.setdefault("accounts", {})
    any_first_run = not any(accounts.values())
    all_posts: list[str] = []

    for env_var, label in _GH_ACCOUNTS:
        token = os.environ.get(env_var, "")
        if not token:
            continue
        account_state = accounts.setdefault(label, {})
        first_run = not account_state
        try:
            posts, account_state = await _gh_poll_account(
                token, label, account_state, first_run, loop)
        except Exception as e:  # noqa: BLE001
            logger.warning("github poll for %s crashed: %s", label, e)
            continue
        accounts[label] = account_state
        all_posts.extend(
            (f"[{label}] " + p) if not p.startswith(f"[{label}] ") else p
            for p in posts
        )

    state["accounts"] = accounts
    _gh_save(state)
    if any_first_run:
        configured = [lbl for _, lbl in _GH_ACCOUNTS
                      if os.environ.get(_[0], "")]
        await _send(chan, f"📡 GitHub watching is on for: {', '.join(configured) or 'no accounts'}"
                          f" — I'll ping here on new repos, pushes/commits, "
                          f"PRs, issues and mentions.")
        return
    for p in all_posts:
        await _send(chan, p)


# ── Morning briefing ─────────────────────────────────────────────────────────
def _briefing_weather() -> str:
    """One-line current weather. Single source of truth: core/briefing."""
    try:
        from core.briefing import weather_line
        return weather_line()
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing weather failed: %s", e)
        return ""


def _briefing_reminders_today() -> str:
    import time, datetime
    items = _dr_load()
    now = time.time()
    end = now + 86400
    todays = [r for r in items if r.get("enabled", True)
              and now <= r.get("next_fire", 0) <= end]
    if not todays:
        return ""
    todays.sort(key=lambda r: r.get("next_fire", 0))
    return "\n".join(
        f"• {datetime.datetime.fromtimestamp(r['next_fire']).strftime('%H:%M')} "
        f"— {r.get('text', '')}" for r in todays)


def _briefing_github() -> str:
    # 2026-07-24: two accounts (Owner + zara-agent). Summarize both.
    parts: list[str] = []
    for env_var, label in _GH_ACCOUNTS:
        token = os.environ.get(env_var, "")
        if not token:
            continue
        try:
            r = _gh_get("/notifications", token, {"all": "false", "per_page": 50})
            if r.status_code == 200:
                n = len(r.json())
                if n:
                    parts.append(f"{label}: {n} unread")
                else:
                    parts.append(f"{label}: caught up ✅")
            elif r.status_code in (401, 403):
                parts.append(f"{label}: 401 (token dead)")
        except Exception:  # noqa: BLE001
            parts.append(f"{label}: error")
    if not parts:
        return ""
    return " · ".join(parts)


def _briefing_calendar() -> str:
    """Today's events from a Google Calendar private iCal URL (no OAuth).
    Simple VEVENT parse — non-recurring events for today; UTC times → local."""
    from core.config import CAL_ICAL_URL
    if not CAL_ICAL_URL:
        return ""
    import requests, datetime, re
    try:
        txt = requests.get(CAL_ICAL_URL, timeout=15).text
    except Exception as e:  # noqa: BLE001
        logger.warning("calendar fetch failed: %s", e)
        return ""
    txt = txt.replace("\r\n", "\n").replace("\n ", "")  # unfold folded lines
    today = datetime.date.today()
    events = []
    for block in txt.split("BEGIN:VEVENT")[1:]:
        block = block.split("END:VEVENT")[0]
        ms = re.search(r"\nDTSTART[^:\n]*:([0-9TZ]+)", block)
        if not ms:
            continue
        raw = ms.group(1)
        try:
            d = datetime.datetime.strptime(raw[:8], "%Y%m%d").date()
        except Exception:
            continue
        if d != today:
            continue
        tm = ""
        if "T" in raw and len(raw) >= 13:
            try:
                dt = datetime.datetime.strptime(raw[:15], "%Y%m%dT%H%M%S")
                if raw.endswith("Z"):  # UTC → local (Asia/Kolkata +5:30)
                    dt += datetime.timedelta(hours=5, minutes=30)
                tm = dt.strftime("%H:%M")
            except Exception:
                tm = ""
        msum = re.search(r"\nSUMMARY[^:\n]*:(.*)", block)
        summary = (msum.group(1).strip() if msum else "(event)")
        events.append((tm or "99:99", summary))
    if not events:
        return ""
    events.sort()
    return "\n".join(f"• {(t + ' — ') if t != '99:99' else ''}{s}"
                     for t, s in events)


async def _morning_briefing():
    import datetime
    ch = _find_channel(_clients.get("zara"), "general")
    if ch is None:
        return
    reflection = ""
    try:
        reflection = _gw.memory._meta_get(DISCORD_CHAT_ID, "morning_reflection", "") or ""
        if reflection:
            _gw.memory._meta_set(DISCORD_CHAT_ID, "morning_reflection", "")
    except Exception:  # noqa: BLE001
        reflection = ""
    from core.briefing import compose_briefing_cached
    intro, sections = await compose_briefing_cached(gateway=_gw, reflection=reflection,
                                                    include_news=True,
                                                    surface="discord")
    parts = [f"\U0001F305 {intro}",
             f"\U0001F4C5 {datetime.datetime.now().strftime('%A, %d %B %Y')}"]
    for _title, _body in sections:
        parts.append(f"\n**{_title}:**\n{_body}")
    await _send(ch, "\n".join(parts))


# ── Text-to-speech (Hindi / Hinglish + English auto) ─────────────────────────
# Common romanized-Hindi function words. If the text is Latin script but
# peppered with these, it's Hinglish — so we use the Hindi neural voice, which
# reads it with a natural Indian accent instead of mangling it in en-US.
_HINGLISH_RE = re.compile(
    r"\b(hai|hain|ho|hu|hoon|hun|kya|kyu|kyun|nahi|nahin|naa|haan|accha|acha|"
    r"theek|thik|kar|karo|karna|karu|karungi|raha|rahi|rahe|tha|thi|the|tu|"
    r"tum|tujhe|tumhe|mera|meri|tera|teri|apna|apni|yaar|bhai|jaan|baby|kaise|"
    r"abhi|bas|chal|chalo|matlab|wala|wali|hoga|hogi|lo|le|de|dekh|sun|suno|"
    r"bata|batao|kuch|sab|phir|bhi|main|mujhe|kaun|kahan|kab|aur|par|toh|tabhi|"
    r"mat|jao|aao|aaja|milte|milenge|pyaar|dil|zindagi|thoda|bahut|sahi)\b",
    re.IGNORECASE)
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002300-\U000023FF\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F\U0000200D\U000024C2\U00002122\U00003030]+")


def _is_hindi(text: str) -> bool:
    if re.search(r"[ऀ-ॿ]", text):
        return True
    hits = len(_HINGLISH_RE.findall(text))
    words = max(1, len(re.findall(r"[A-Za-z]+", text)))
    return hits >= 2 or (hits / words) > 0.18


def _clean_for_tts(text: str) -> str:
    """Strip URLs, markdown and emoji so the voice doesn't read them aloud."""
    t = re.sub(r"https?://\S+", "", text or "")
    t = re.sub(r"`{1,3}", "", t)
    t = re.sub(r"[*_~#>|]", "", t)
    t = _EMOJI_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


async def _tts(text: str, out_path: Path) -> bool:
    """Synthesize text → OGG voice note. Uses the Hindi neural voice for
    Devanagari OR romanized Hinglish (much better Hindi pronunciation), else
    English; cleans markdown/emoji and tunes pace + bitrate for clarity."""
    clean = _clean_for_tts(text) or text
    # FRIDAY-style single English voice — she always speaks English (she still
    # understands Hindi via STT, she just replies in English). One voice, no
    # language detection → simpler + faster.
    voice = os.environ.get("VOICE_NAME", "en-IE-EmilyNeural")
    rate = os.environ.get("VOICE_RATE", "+0%")
    pitch = os.environ.get("VOICE_PITCH", "+0Hz")
    mp3 = out_path.with_suffix(".mp3")
    try:
        import edge_tts
        await edge_tts.Communicate(clean[:1500], voice, rate=rate, pitch=pitch).save(str(mp3))
    except Exception as e:  # noqa: BLE001
        logger.warning("tts edge-tts failed: %s", e)
        return False
    try:
        # ffmpeg transcode is blocking (up to 30s) — run it in a thread so it
        # never stalls the Discord event loop / heartbeat. Every other blocking
        # call in this file is offloaded the same way; this one was the last
        # sync call left directly on an async def.
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3), "-c:a", "libopus",
             "-b:a", "96k", str(out_path)], capture_output=True, timeout=30))
    except Exception:  # noqa: BLE001
        pass
    try:
        mp3.unlink(missing_ok=True)
    except Exception:
        pass
    return out_path.exists() and out_path.stat().st_size > 200


async def _send_voice_message(channel, ogg_path: Path) -> bool:
    """Send a native Discord VOICE MESSAGE (inline waveform + play button), not
    a plain file attachment. Needs the IS_VOICE_MESSAGE flag (1<<13) plus
    duration_secs + a waveform, which discord.File can't set — so we POST the
    raw multipart message with Zara's bot token."""
    import base64
    import json as _json
    import requests
    token = DISCORD_TOKENS.get("zara")
    if not token:
        return False
    loop = asyncio.get_event_loop()

    def _probe():
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", str(ogg_path)],
                capture_output=True, text=True, timeout=10)
            return float((r.stdout or "").strip() or 2.0)
        except Exception:  # noqa: BLE001
            return 2.0
    dur = await loop.run_in_executor(None, _probe)
    # Discord just needs a plausible 1–256-byte waveform; synthesize a wavy one.
    wf = bytes((30 + (i * 61) % 200) for i in range(48))
    payload = {"flags": 1 << 13, "attachments": [{
        "id": "0", "filename": "voice-message.ogg",
        "duration_secs": round(dur, 2),
        "waveform": base64.b64encode(wf).decode()}]}

    def _post():
        with open(ogg_path, "rb") as fh:
            return requests.post(
                f"https://discord.com/api/v10/channels/{channel.id}/messages",
                headers={"Authorization": f"Bot {token}", "User-Agent": "zara"},
                data={"payload_json": _json.dumps(payload)},
                files={"files[0]": ("voice-message.ogg", fh, "audio/ogg")},
                timeout=30)
    try:
        r = await loop.run_in_executor(None, _post)
        if r.status_code in (200, 201):
            return True
        logger.warning("voice message %s: %s", r.status_code, r.text[:200])
        return False
    except Exception as e:  # noqa: BLE001
        logger.warning("voice message send failed: %s", e)
        return False


async def _speak_to_channel(channel, text: str) -> bool:
    import time
    out = Path(DATA_DIR) / "voice" / f"speak_{int(time.time()*1000)}.ogg"
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = await _tts(text, out)
    if ok:
        # Prefer a real voice message; fall back to a file attachment if the
        # voice-message API rejects it.
        sent = await _send_voice_message(channel, out)
        if not sent:
            try:
                await channel.send(file=discord.File(str(out)))
            except Exception as e:  # noqa: BLE001
                logger.warning("voice send failed: %s", e)
                ok = False
    try:
        out.unlink(missing_ok=True)
    except Exception:
        pass
    return ok


# ── Proactive check-in ───────────────────────────────────────────────────────
async def _proactive():
    ch = _find_channel(_clients.get("zara"), "general")
    if ch is None:
        return
    try:
        from gateway.agent_loop import CallContext
        sess = _gw.session_for(DISCORD_CHAT_ID)
        ctx = CallContext(gateway=_gw, session=sess, chat_id=DISCORD_CHAT_ID)
        prompt = ("(Proactive check-in: reach out to Owner unprompted in 1–2 "
                  "warm, specific sentences — reference recent context or nudge "
                  "something useful. Not generic, no 'how can I help'.)")
        try:
            res = await _gw.loop.run_turn(sess, prompt, ctx=ctx)
        finally:
            sess.mark_synthetic(prompt)
        import re
        txt = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "",
                     res.assistant_text or "", flags=re.IGNORECASE)
        if txt.strip():
            await _send(ch, txt)
    except Exception as e:  # noqa: BLE001
        logger.warning("proactive failed: %s", e)


# ── Sleep / wakeup (iPhone shortcut → Discord) ───────────────────────────────
async def _zara_say(prompt: str) -> str:
    """Generate a reply in Zara's voice (persona + context) without polluting
    memory — used for proactive-style one-liners."""
    from gateway.agent_loop import CallContext
    import re
    sess = _gw.session_for(DISCORD_CHAT_ID)
    ctx = CallContext(gateway=_gw, session=sess, chat_id=DISCORD_CHAT_ID)
    try:
        res = await _gw.loop.run_turn(sess, prompt, ctx=ctx)
    finally:
        sess.mark_synthetic(prompt)
    return re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "",
                  res.assistant_text or "", flags=re.IGNORECASE).strip()


async def _handle_sleep():
    ch = _find_channel(_clients.get("zara"), "general")
    if ch is None:
        return
    # Record the sleep trigger so main_v2's dreaming/consolidation loop fires
    # (when it's alive / Telegram is back) — harmless to write now.
    try:
        import datetime
        mem = getattr(_gw, "memory", None)
        if mem is not None:
            mem._meta_set(DISCORD_CHAT_ID, "last_sleep_trigger",
                          datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            mem._meta_set(DISCORD_CHAT_ID, "dream_done", "0")
    except Exception as e:  # noqa: BLE001
        logger.warning("sleep meta failed: %s", e)
    try:
        txt = await _zara_say("(Owner just turned on sleep mode for the night. "
                              "Say a warm, short goodnight in your voice — 1–2 "
                              "sentences.)")
    except Exception:  # noqa: BLE001
        txt = ""
    await _send(ch, txt or "Goodnight, Owner 🌙 sleep well.")


async def _handle_wakeup():
    ch = _find_channel(_clients.get("zara"), "general")
    if ch is None:
        return
    try:
        txt = await _zara_say("(Owner just woke up / turned off sleep mode. "
                              "Greet him warmly and briefly — 1–2 sentences, a "
                              "gentle nudge into the day.)")
    except Exception:  # noqa: BLE001
        txt = ""
    await _send(ch, txt or "Morning, Owner ☀️ hope you slept well.")


# ── Telegram comeback watcher ────────────────────────────────────────────────
_tg_state = {"reachable": None, "global_outage": False}
_tg_next = 0.0


async def _tg_watch():
    import socket

    def probe(host):
        try:
            s = socket.create_connection((host, 443), timeout=6)
            s.close()
            return True
        except Exception:
            return False

    loop = asyncio.get_event_loop()
    ok = await loop.run_in_executor(None, probe, "149.154.167.51")  # Telegram DC4
    prev = _tg_state["reachable"]
    _tg_state["reachable"] = ok
    if not ok:
        # Telegram is down. Is the rest of the internet down too? A raw-IP TCP
        # connect to Cloudflare (no DNS) tells us if this is a whole-Pi network
        # outage vs. a Telegram-specific block. If the whole net is gone, this is
        # NOT the India ban — remember that so we stay quiet when it recovers.
        net = await loop.run_in_executor(None, probe, "1.1.1.1")
        if not net:
            _tg_state["global_outage"] = True
        return
    if prev is False:
        if _tg_state["global_outage"]:
            # Telegram came back together with the rest of the Pi's network:
            # a local outage recovering, not the ban lifting. Don't announce.
            _tg_state["global_outage"] = False
            return
        ch = _find_channel(_clients.get("zara"), "general")
        if ch:
            await _send(ch, "📡 Telegram looks reachable again — the ban may "
                            "have lifted. Your Telegram Zara should reconnect.")
    _tg_state["global_outage"] = False


# ── Health watcher → #status (down/recover alerts) ───────────────────────────
_health_state: dict = {}
_health_next = 0.0


async def _health_check():
    """Probe the stack; post to #status only on a state CHANGE (down/recover).
    First run seeds silently. Discord itself is obviously up (we're running)."""
    import subprocess
    import requests
    loop = asyncio.get_event_loop()

    def probe():
        def p(pat, exact=False):
            try:
                cmd = ["pgrep", "-x", pat] if exact else ["pgrep", "-f", pat]
                return subprocess.run(cmd, capture_output=True, timeout=5).returncode == 0
            except Exception:
                return False

        def http(url):
            try:
                return requests.get(url, timeout=5).status_code == 200
            except Exception:
                return False
        return {
            "ollama": http("http://localhost:11434/api/tags"),
            "main bot": p("[p]ython3 -u main_v2"),
            "cloudflared": p("cloudflared", exact=True),
            "PWA": http("http://localhost:8090/ping"),
        }

    st = await loop.run_in_executor(None, probe)
    msgs = []
    for svc, up in st.items():
        prev = _health_state.get(svc)
        _health_state[svc] = up
        if prev is None:
            continue  # seed on first run
        if prev and not up:
            msgs.append(f"⚠️ **{svc}** went DOWN")
        elif not prev and up:
            msgs.append(f"✅ **{svc}** recovered")
    if msgs:
        ch = _find_channel(_clients.get("zara"), "status")
        if ch:
            for m in msgs:
                await _send(ch, m)


_sched_fired: dict = {}


async def _scheduler():
    """Fire scheduled posts at local clock times (once/day each)."""
    import datetime
    await asyncio.sleep(25)  # let the clients connect first
    jobs = {"news-10:00": ("10:00", _run_news),
            "news-22:00": ("22:00", _run_news),
            "german-09:00": ("09:00", _run_german),
            "briefing-08:00": ("08:00", _morning_briefing),
            "proactive-13:00": ("13:00", _proactive),
            "proactive-19:00": ("19:00", _proactive)}
    # Self-initiated outreach — silenced by /proactive off (reads the live flag).
    # The morning briefing is deliberately NOT in here. It's a fixed 08:00
    # digest Owner expects, not Zara deciding to talk at him, and he asked for
    # it to keep coming with proactive off. The Telegram side never gated it
    # either (cron.jobs.tick_proactive_messenger calls maybe_send
    # unconditionally after the messenger's own tick), so gating it here made
    # the two surfaces disagree about the same 08:00 briefing.
    proactive_jobs = set(jobs) - {"briefing-08:00"}
    import core.config as _cfg
    while True:
        try:
            now = datetime.datetime.now()
            today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
            for key, (slot, fn) in jobs.items():
                if hm == slot and _sched_fired.get(key) != today:
                    if key in proactive_jobs and not _cfg.PROACTIVE_ENABLED:
                        logger.info("scheduler: skipping %s (proactive off)", key)
                        continue  # don't mark fired; re-enabling can let it run
                    _sched_fired[key] = today
                    logger.info("scheduler: firing %s", key)
                    asyncio.create_task(fn())
            await _dr_tick()  # fire any due Discord reminders
            await _sa_tick()  # fire any due scheduled sub-agent tasks
            # on-demand morning briefing (the PWA /api/morning, hit by the
            # iPhone shortcut, drops this trigger file — Telegram-free path)
            try:
                for _fname, _fn in (("morning_trigger", _morning_briefing),
                                    ("sleep_trigger", _handle_sleep),
                                    ("wakeup_trigger", _handle_wakeup)):
                    _trig = Path(DATA_DIR) / _fname
                    if _trig.exists():
                        _trig.unlink(missing_ok=True)
                        logger.info("scheduler: %s fired", _fname)
                        asyncio.create_task(_fn())
            except Exception as e:  # noqa: BLE001
                logger.warning("trigger check failed: %s", e)
            global _gh_next, _tg_next
            import time as _t
            if _t.time() >= _gh_next:
                _gh_next = _t.time() + 300  # GitHub watch every ~5 min
                asyncio.create_task(_gh_poll())
            if _t.time() >= _tg_next:
                _tg_next = _t.time() + 600  # Telegram comeback watch ~10 min
                asyncio.create_task(_tg_watch())
            global _health_next
            if _t.time() >= _health_next:
                _health_next = _t.time() + 180  # health watch every 3 min
                asyncio.create_task(_health_check())
        except Exception as e:  # noqa: BLE001
            logger.warning("scheduler tick error: %s", e)
        await asyncio.sleep(30)  # <60s so every target minute is hit once


async def _save_attachments(message) -> list:
    """Download any file attachments on a message to the phone, return paths."""
    out = []
    atts = getattr(message, "attachments", None) or []
    stickers = getattr(message, "stickers", None) or []
    if not atts and not stickers:
        return out
    d = Path(DATA_DIR) / "discord_uploads"
    d.mkdir(parents=True, exist_ok=True)
    # Stickers are not attachments; save a still so she can see them.
    for st in stickers:
        try:
            fmt = str(getattr(st, "format", "")).rsplit(".", 1)[-1].lower()
            if fmt == "lottie":
                jp = d / f"{message.id}_sticker_{st.id}.json"
                await st.save(str(jp))
                from rlottie_python import LottieAnimation
                an = LottieAnimation.from_file(str(jp))
                p = d / f"{message.id}_sticker_{st.id}.png"
                an.save_frame(str(p), frame_num=max(
                    0, an.lottie_animation_get_totalframe() // 2))
                jp.unlink(missing_ok=True)
            else:
                p = d / f"{message.id}_sticker_{st.id}.{'gif' if fmt == 'gif' else 'png'}"
                await st.save(str(p))
            out.append(str(p))
        except Exception as e:  # noqa: BLE001
            logger.warning("sticker save failed: %s", e)
    for att in atts:
        try:
            safe = (att.filename or "file").replace("/", "_").replace("\\", "_")
            p = d / f"{message.id}_{safe}"
            await att.save(str(p))
            out.append(str(p))
        except Exception as e:  # noqa: BLE001
            logger.warning("attachment save failed: %s", e)
    return out


async def _handle_docs(channel, question: str, paths: list):
    """#docs flow: index uploaded documents locally (RAG), make the latest
    one the focus, then answer the question if one was included."""
    from core import doc_qa
    loop = asyncio.get_event_loop()
    lines, last_id = [], None
    for p in paths:
        try:
            r = await loop.run_in_executor(None, doc_qa.get_store().ingest, p)
            if r.get("ok"):
                last_id = r.get("doc_id")
                lines.append(f"📑 indexed **{r['name']}** ({r['chunks']} chunks)")
            else:
                lines.append(f"⚠️ couldn't index {os.path.basename(p)}: {r.get('error')}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"⚠️ error indexing {os.path.basename(p)}: {e}")
    if last_id:
        _state["last_doc_id"] = last_id  # latest upload = the focus
    msg = "\n".join(lines)
    if question:
        try:
            ans = await loop.run_in_executor(
                None, lambda: doc_qa.answer(question, doc_id=last_id))
            msg += "\n\n" + (ans or "(no answer)")
        except Exception as e:  # noqa: BLE001
            msg += f"\n\n⚠️ couldn't answer: {e}"
    else:
        msg += "\n\nAsk me anything about it 👇 (I'll focus on this file)"
    await _send(channel, msg)


async def _answer_latest_doc(channel, question: str):
    """Text-only question in #docs → answer from the latest indexed doc
    (falls back to all docs if none is focused yet)."""
    from core import doc_qa
    did = _state.get("last_doc_id")
    try:
        ans = await asyncio.get_event_loop().run_in_executor(
            None, lambda: doc_qa.answer(question, doc_id=did))
        await _send(channel, ans or "(no answer — drop a document here first)")
    except Exception as e:  # noqa: BLE001
        await _send(channel, f"⚠️ couldn't answer: {e}")


async def _handle_voice(channel, text: str, paths: list):
    """#voice flow: transcribe an uploaded audio clip, then let Zara respond
    to what was said."""
    from utils.voice_handler import transcribe_voice
    loop = asyncio.get_event_loop()
    for p in paths:
        # hybrid = Hindi-preferred mixed transcription (best for Hinglish)
        tx = await loop.run_in_executor(None, transcribe_voice, Path(p), "hybrid")
        if not tx:
            await _send(channel, f"⚠️ couldn't transcribe {os.path.basename(p)}")
            continue
        await _send(channel, f"📝 **Transcript:** {tx}")
        try:
            res = await _gw.handle_user_message(DISCORD_CHAT_ID, tx)
            import re
            reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "",
                           res.assistant_text or "", flags=re.IGNORECASE)
            if reply:
                await _send_as_persona(channel, reply)
                # voice-in → voice-out: speak the reply back too
                await _speak_to_channel(channel, reply)
        except Exception as e:  # noqa: BLE001
            logger.warning("voice→zara failed: %s", e)


_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".heic", ".heif", ".tiff")


def _is_image_set(paths: list) -> bool:
    return any(str(p).lower().endswith(_IMAGE_EXTS) for p in (paths or []))


async def _handle_vision(channel, text: str, paths: list):
    """Photo flow: the VLM 'sees' the image (internally), then Zara RESPONDS to
    it in her own voice — reacts / answers — instead of narrating it back. Owner
    can already see the photo; he wants her take, not a description."""
    from tools.video_tools import describe_image
    loop = asyncio.get_event_loop()
    imgs = [p for p in paths if _is_image_set([p])] or paths
    for p in imgs:
        try:
            seen = await loop.run_in_executor(
                None, describe_image, Path(p),
                "Describe this image in full detail — people, objects, any text, "
                "the setting, mood, and anything notable.")
        except Exception as e:  # noqa: BLE001
            await _send(channel, f"⚠️ couldn't view that image: {e}")
            continue
        if not seen:
            await _send(channel, "⚠️ couldn't make out that image.")
            continue
        ask = (text or "").strip()
        composed = (
            f"(Owner shared a photo with you. You can see it — here's what's in "
            f"it: {seen})\n\n"
            + (f'He says: "{ask}"\n\n' if ask else "")
            + "Respond to him in YOUR voice based on the photo — react to it, "
              "answer him, or help. He can already see the photo, so do NOT "
              "describe it back to him."
        )
        try:
            res = await _gw.handle_user_message(DISCORD_CHAT_ID, composed)
            reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "",
                           res.assistant_text or "", flags=re.IGNORECASE)
            await _send_as_persona(channel, reply or "…")
        except Exception as e:  # noqa: BLE001
            logger.warning("vision→zara failed: %s", e)
            await _send(channel, "saw it, but couldn't form a reply 😅")


async def _handle_video_link(channel, url: str, question: str):
    """Paste a YouTube/IG/TikTok link → analyze the video and explain it."""
    from gateway.agent_loop import CallContext
    from tools.video_tools import analyze_video_fn
    await _send(channel, "🎬 watching that — one sec…")
    ctx = CallContext(gateway=_gw, session=_gw.session_for(DISCORD_CHAT_ID),
                      chat_id=DISCORD_CHAT_ID)
    try:
        info = await analyze_video_fn({"url": url}, ctx=ctx)
    except Exception as e:  # noqa: BLE001
        await _send(channel, f"⚠️ couldn't fetch that video: {e}")
        return
    q = question.strip() or "Summarize what happens in this video."
    summary = await asyncio.get_event_loop().run_in_executor(
        None, _ollama_once,
        f"{q}\n\nVideo data (title / transcript / frame descriptions):\n"
        f"{(info or '')[:7000]}")
    await _send(channel, summary or info or "(couldn't analyze the video)")


# ── per-bot client factory ───────────────────────────────────────────────────
def _make_client(pet: str, canonical):
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    identity = canonical or "zara"  # channel-ownership key

    async def on_ready():
        logger.info("✅ %s online as %s", pet, client.user)
        if canonical is None:
            asyncio.create_task(_ensure_pc_channel(client))
            asyncio.create_task(_ensure_agent_reports_channel(client))

    async def on_message(message):
        if (canonical is None and not message.author.bot and _allowed(message)
                and (getattr(message.channel, "name", "") or "").lower() == "pc"):
            _txt = _strip_mention(message, client).strip()
            if _txt:
                await _relay_to_orb(message.channel, _txt)
            return
        if not _allowed(message) or not _addressed(message, client, identity):
            return
        text = _name_bot_mentions(_strip_mention(message, client))
        saved = await _save_attachments(message)
        if not text and not saved:
            return
        # Remember where we're talking so delegated results land here.
        _state["channel_id"] = message.channel.id
        # Mode switch (Zara only): /mode casual|friday|flirty|jarvis|pro|hermes.
        # Shared file → also changes Telegram + PWA persona.
        if canonical is None and text:
            m = _mode_command(text)
            if m is not None:
                if m and _set_mode(m):
                    await _send(message.channel, f"✅ mode → **{m}**")
                else:
                    await _send(message.channel, "Modes: " + ", ".join(sorted(_VALID_MODES))
                                + "\nUse e.g. `/mode casual` (or `flirty`).")
                return
        async with _typing_cm(message, canonical, text):
            try:
                # Attachments: in #docs, index them (RAG) + answer; elsewhere
                # hand the saved path to the agent/Zara so it can use the file.
                ch_name = (getattr(message.channel, "name", "") or "").lower()
                is_docs = ch_name.startswith("docs") or ch_name == "documents"
                if saved and is_docs:
                    await _handle_docs(message.channel, text, saved)
                    return
                if saved and ch_name.startswith("voice"):
                    await _handle_voice(message.channel, text, saved)
                    return
                # Images anywhere → vision, so she can actually SEE a photo
                # dropped in #general (not only in #vision).
                if saved and (ch_name.startswith("vision") or _is_image_set(saved)):
                    if pet in ("zoya", "myra", "sia", "nova", "rhea") and _is_image_set(saved):
                        # her own photo reply: the picture goes into HER chat as text, never into Zara's session
                        from tools.video_tools import describe_image
                        _seen = ""
                        try:
                            _seen = await asyncio.get_event_loop().run_in_executor(
                                None, describe_image, Path([p for p in saved if _is_image_set([p])][0]),
                                "Describe this image in detail: people, objects, text, setting, mood.")
                        except Exception as e:  # noqa: BLE001
                            logger.warning("%s vision failed: %s", pet, e)
                        text = (f"[Owner sent you a photo. It shows: {_seen}] " if _seen else
                                "[Owner sent you a photo you could not make out] ") + (text or "")
                        saved = [p for p in saved if not _is_image_set([p])]   # other files still go to her
                    else:
                        await _handle_vision(message.channel, text, saved)
                        return
                # text-only follow-up in #docs → answer from the latest doc
                if not saved and is_docs and text and canonical is None:
                    await _answer_latest_doc(message.channel, text)
                    return
                if saved:
                    note = "\n".join(f"[Attached file saved at: {p}]" for p in saved)
                    text = (text + "\n\n" + note).strip() if text else (
                        "Owner attached a file — take a look and help with it.\n" + note)
                # Video link → download + explain (Zara channels only)
                if canonical is None and text:
                    try:
                        from utils.reel_dl import extract_reel_url
                        vurl = extract_reel_url(text)
                    except Exception:  # noqa: BLE001
                        vurl = None
                    if vurl:
                        await _handle_video_link(
                            message.channel, vurl, text.replace(vurl, ""))
                        return
                cc = _channel_context(ch_name)  # tell the bot where it is
                if canonical is None:
                    # Zara — full gateway (memory, persona, tools). The channel
                    # context goes in a session extra (system prompt), not the
                    # user message, so it doesn't pollute memory.
                    try:
                        _gw.session_for(DISCORD_CHAT_ID).set_extra("discord_channel", cc)
                    except Exception:  # noqa: BLE001
                        pass
                    if await _maybe_girl_round(message, text):
                        return
                    result = await _gw.handle_user_message(DISCORD_CHAT_ID, text)
                    import re
                    reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "",
                                   result.assistant_text or "", flags=re.IGNORECASE)
                    await _send_as_persona(message.channel, reply or "…")
                elif (message.guild is None and pet in ("zoya", "myra", "sia", "nova", "rhea")):
                    # DM with one girl: she talks as herself, no research agent.
                    reply = ""
                    try:
                        reply = await _girl_reply(pet, message.channel, text)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("%s DM failed: %s", pet, e)
                    if reply:
                        await _send(message.channel, reply)
                        _notes_add(pet, f"{time.strftime('%Y-%m-%d %H:%M')} DM Owner: {text[:140]} | me: {reply[:140]}")
                        return
                    await _send(message.channel, "…")
                else:
                    # Sub-agent — give it the RECENT CHANNEL HISTORY for
                    # continuity (so it remembers what was already said here),
                    # plus the channel context, then the new message.
                    history = await _recent_history(
                        message.channel, limit=8, exclude_id=message.id)
                    task = cc
                    if history:
                        task += ("\n\nRecent conversation in this channel "
                                 "(oldest first):\n" + history)
                    task += f"\n\nOwner now says:\n{text}"
                    import agents.subagent_base as sab
                    # 2026-12-20 (Owner): agents get Zara's chat, and write into her
                    # memory, only when Zara hands them a task. Talking to one
                    # directly keeps both out.
                    res = await sab.SubAgentRunner.run(
                        canonical, task, {"gateway": _gw, "no_chat_context": True}, None)
                    await _send(message.channel, res.output or "(no output)",
                                files=getattr(res, "files", None))
            except Exception as e:  # noqa: BLE001
                logger.exception("%s handler failed: %s", pet, e)
                await _send(message.channel, f"⚠️ hit a snag: {e}")

    client.event(on_ready)
    client.event(on_message)
    return client


# ── Zara-Craft → Discord ping bridge ─────────────────────────────────────────
# The in-game brain (zara_server.py, a separate process) can't touch the bot's
# discord client, so when Owner asks her in-game to ping him she appends a line
# to this outbox file; we tail it and DM him. Start at EOF so a restart doesn't
# replay stale pings.
_GAME_OUTBOX = Path(os.path.expanduser("~/.zara_game_outbox.jsonl"))
_game_outbox_pos = None  # byte offset into the outbox; None = uninitialised


async def _deliver_game_ping(text: str):
    """Surface a ping that originated inside Zara-Craft — both as a DM to
    Owner and in the #zara-craft channel, so he sees it wherever he is."""
    client = _clients.get("zara")
    if client is None:
        return
    body = f"🎮 *from Zara-Craft* — {text}"
    # 1. DM Owner (direct notification)
    if DISCORD_OWNER_ID:
        try:
            uid = int(DISCORD_OWNER_ID)
            user = client.get_user(uid) or await client.fetch_user(uid)
            dm = user.dm_channel or await user.create_dm()
            await _send(dm, body)
        except Exception as e:  # noqa: BLE001
            logger.warning("game ping DM failed: %s", e)
    # 2. Post in the #zara-craft channel
    try:
        ch = _find_channel(client, "zara-craft")
        if ch is not None:
            await _send(ch, body)
    except Exception as e:  # noqa: BLE001
        logger.warning("game ping channel post failed: %s", e)


async def _game_outbox_poll():
    """Tail the in-game ping outbox and DM each new line to Owner.

    We deliver only pings whose timestamp is after this process started, so
    a restart never replays stale pings — but a brand-new ping in a
    freshly-created file (the common case) still goes through. A byte offset
    avoids re-reading lines we've already seen.
    """
    global _game_outbox_pos
    import json as _json
    import datetime as _dt
    start_ts = _dt.datetime.now().isoformat()
    await asyncio.sleep(20)  # let the clients connect first
    while True:
        try:
            if _GAME_OUTBOX.exists():
                size = _GAME_OUTBOX.stat().st_size
                if _game_outbox_pos is None or _game_outbox_pos > size:
                    _game_outbox_pos = 0  # first run / truncation → read, time-filter
                if size > _game_outbox_pos:
                    with _GAME_OUTBOX.open("r", encoding="utf-8") as f:
                        f.seek(_game_outbox_pos)
                        chunk = f.read()
                        _game_outbox_pos = f.tell()
                    for line in chunk.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = _json.loads(line)
                            txt = (obj.get("text") or "").strip()
                            ts = obj.get("ts") or ""
                        except Exception:  # noqa: BLE001
                            txt, ts = line, ""
                        # skip pings created before this process started
                        if ts and ts < start_ts:
                            continue
                        if txt:
                            await _deliver_game_ping(txt)
            else:
                _game_outbox_pos = None
        except Exception as e:  # noqa: BLE001
            logger.warning("game outbox poll error: %s", e)
        await asyncio.sleep(4)


async def main():
    global _gw
    _load_subagents()
    _gw = await _build_gateway()
    try:
        from tools.health_tools import _SECRETS
        _miss = [lbl for env, lbl, _ in _SECRETS if not os.environ.get(env)]
        if _miss:
            logger.warning('⚠️ STARTUP: unset secrets -> %s (related tools will fail). Add them to ~/.agent_env.', ', '.join(_miss))
        else:
            logger.info('✅ STARTUP: all known integration secrets present.')
    except Exception as _e:
        logger.warning('secrets check skipped: %s', _e)
    # Auto-delegation: when Zara delegates, the agent's own bot posts the
    # result in the active channel (instead of the absent telethon path).
    _gw.delegation_sink = _deliver_via_bot
    logger.info("gateway ready (%d skills)", len(_gw.registry))

    async def _run(pet, canonical, token):
        """Guard each bot so one bad token / missing intent doesn't take
        down the others — and retry transient network/DNS failures instead
        of dying permanently.

        A fresh client is built per attempt (a client is single-use once
        start() has run). Permanent errors (bad token / missing intent) are
        logged once and NOT retried; transient errors (DNS/connection, e.g.
        the network-not-ready race at boot) back off and try again so the
        bot self-heals without needing a service restart.
        """
        import aiohttp  # discord.py dependency; always present
        backoff = 5
        while True:
            client = _make_client(pet, canonical)
            _clients[pet] = client  # keep the live client discoverable
            try:
                await client.start(token)
                return  # clean return == graceful shutdown; stop retrying
            except discord.PrivilegedIntentsRequired:
                logger.error("%s: enable 'MESSAGE CONTENT INTENT' for this app in the "
                             "dev portal (Bot tab → Privileged Gateway Intents → Save)", pet)
                return  # permanent — no retry
            except discord.LoginFailure:
                logger.error("%s: invalid token — re-copy it from Bot → Reset Token", pet)
                return  # permanent — no retry
            except (aiohttp.ClientConnectionError, discord.GatewayNotFound,
                    discord.HTTPException, OSError) as e:
                logger.warning("%s: transient network error (%s: %s) — retrying in %ds",
                               pet, e.__class__.__name__, e, backoff)
            except Exception as e:  # noqa: BLE001
                logger.exception("%s: client error — retrying in %ds: %s", pet, backoff, e)
            try:
                if not client.is_closed():
                    await client.close()
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 300)  # cap retry backoff at 5 min

    tasks = []
    started = []
    for pet, token in DISCORD_TOKENS.items():
        if not token:
            logger.warning("no token for %s — skipping (set DISCORD_TOKEN_%s)",
                           pet, pet.upper())
            continue
        canonical = DISCORD_AGENT_MAP.get(pet)  # None for zara
        tasks.append(asyncio.create_task(_run(pet, canonical, token)))
        started.append(pet)

    if not tasks:
        logger.error("No Discord tokens set — nothing to run. Add DISCORD_TOKEN_* "
                     "to ~/.agent_env. See this file's docstring for setup.")
        return
    logger.info("starting %d bot(s): %s", len(started), ", ".join(started))
    tasks.append(asyncio.create_task(_scheduler()))  # AI/ML news + German tip
    tasks.append(asyncio.create_task(_game_outbox_poll()))  # Zara-Craft pings
    tasks.append(asyncio.create_task(_idle_chatter_loop()))  # girls chat on their own in group mode
    await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nshutting down.")
