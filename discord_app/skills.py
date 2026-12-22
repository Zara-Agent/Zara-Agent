"""Tools that only the Discord gateway registers."""

from __future__ import annotations

import discord
from core.config import (
    DISCORD_AGENT_MAP,
    DISCORD_OWNER_ID,
    EVOLUTION_MODEL,
    OLLAMA_URL,
)
from pathlib import Path
from discord_app.state import _CANON2PET, _clients, _state, logger
from discord_app.messaging import _acting_client, _active_channel
from discord_app.schedules import (
    _dr_add,
    _dr_load,
    _dr_save,
    _sa_add,
    _sa_load,
    _sa_save,
)
from discord_app.voice import _speak_to_channel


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
