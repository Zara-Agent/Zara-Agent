"""
handlers.py — Registers all Telethon event handlers:
    commands:  /start, /status, /reset, /evolution, /genealogy,
               /reset_evolution, /history, /memory, /proactive, /channel,
               /tools, /design, /fix_tool           ← NEW (tool-engine)
    messages:  private text, group, documents, voice notes
    channel:   @PythonHub monitor
"""
import asyncio
import logging
import re
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

from telethon import TelegramClient, events

from legacy.agent import AndroidAgent
from core.config import ALLOWED_CHAT_IDS, GROUP_ID, PYTHONHUB_CHANNEL, VOICE_DIR
from proactive import ChannelMonitor, ProactiveMessenger
from utils import VoiceHandler, extract_pdf_text

logger = logging.getLogger(__name__)

# These are set by main.py before register_handlers() is called
_channel_monitor: ChannelMonitor | None = None
PROACTIVE_ENABLED_REF = {"value": True}   # mutable wrapper so handlers can toggle it
# 2026-07-31: v2 Gateway instance, so /reset can clear the LIVE session
# buffer (gw.sessions[chat_id]) — see reset_cmd below.
_gateway_ref = None


# ── auth decorator ────────────────────────────────────────────────────────────
def authorized(func):
    @wraps(func)
    async def wrapper(event, *args, **kwargs):
        if event.sender_id not in ALLOWED_CHAT_IDS:
            await event.reply("🚫 Unauthorized")
            return
        return await func(event, *args, **kwargs)
    return wrapper


# ── handler registration ──────────────────────────────────────────────────────
def register_handlers(client: TelegramClient, channel_monitor: ChannelMonitor, memory_store=None, gateway=None):
    global _channel_monitor, _gateway_ref
    _channel_monitor = channel_monitor
    _gateway_ref = gateway

    agent = AndroidAgent(memory_store=memory_store)

    # Global read receipts are now handled dynamically in process_message when response is generated.

    # ── /start ────────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern="/start"))
    @authorized
    async def start_cmd(event):
        await event.reply(
            "🤖 **Self-Modifying Android Agent**\n\n"
            "Full conversation memory · Reacts · Replies · Sends files · Stickers\n\n"
            "**Commands:**\n"
            "/start            — This message\n"
            "/status           — Device info\n"
            "/history [n]      — View recent conversation\n"
            "/memory           — View/edit what I know about you\n"
            "/proactive on|off — Manage random check-ins\n"
            "/voice on|off     — Toggle voice replies for all messages\n"
            "/reset            — Clear chat memory\n"
            "/evolution        — View evolved code status\n"
            "/genealogy [tool] — Show evolution history\n"
            "/reset_evolution <tool> — Reset a tool's DNA\n"
            "/channel on|off   — Toggle @PythonHub monitor\n"
            "/tools [filter]   — List all tools\n"
            "/design <name> | <desc>  — Design a new tool\n"
            "/fix_tool <name> | <problem> — Fix a broken tool\n"
            "\n🤖 **Sub-Agents:**\n"
            "/agent <name> <task> — Run any sub-agent (researcher, gmail, job_hunter, filesystem)\n"
            "/jobs <role> [location] [action] — Job search\n"
            "/jobprofile [set <field> <val>]  — Your job profile\n"
            "/gmail [query]       — Read your Gmail\n"
            "\n🌐 **Web & Search:**\n"
            "/ask <query>         — Perplexity cited search synthesis\n"
            "/search <query>      — Search the web via DDG\n"
            "/fetch <url> [query] — Fetch & summarize a webpage\n"
            "\n💻 **Filesystem & Code:**\n"
            "/run <python code>   — Execute Python code\n"
            "/sendfile <path>     — Send a file to here\n"
            "/filetree [path] [depth] — Show directory tree"
        )

    # ── /status ───────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern="/status"))
    @authorized
    async def status_cmd(event):
        info = await agent.execute_tool("get_device_info", {}, event.chat_id)
        await event.reply(f"🖥️ **Status**\n\n{info}")

    # ── /restart ─────────────────────────────────────────────────────────────
    # Restart the Zara bot services so config/model changes apply. Runs via
    # `systemd-run` (a transient unit in its OWN cgroup) so it survives the
    # service killing this very process during its own restart; the 2s sleep
    # lets the reply deliver first. Watchdog/tts/craft are left running.
    @client.on(events.NewMessage(pattern="/restart"))
    @authorized
    async def restart_cmd(event):
        import subprocess
        await event.reply("\U0001f504 restarting Zara in 2s — back in ~10s…")
        subprocess.Popen(
            ["sudo", "systemd-run", "--no-block", "--unit=zara-selfrestart",
             "bash", "-c",
             "sleep 2; systemctl restart zara-telegram zara-discord "
             "zara-server zara-mcp"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ── /shutdown ────────────────────────────────────────────────────────────
    # Stop the Zara bot services (watchdog stays up for alerts). Same
    # detached-cgroup trick so the stop cannot kill the helper before it
    # fires. To bring Zara back: `sudo systemctl start zara-telegram
    # zara-discord zara-server zara-mcp` (or just zara-telegram).
    @client.on(events.NewMessage(pattern="/shutdown"))
    @authorized
    async def shutdown_cmd(event):
        import subprocess
        await event.reply("\u26d4 shutting Zara down in 2s. Restart via SSH:\n"
                          "`sudo systemctl start zara-telegram zara-discord "
                          "zara-server zara-mcp`")
        subprocess.Popen(
            ["sudo", "systemd-run", "--no-block", "--unit=zara-selfstop",
             "bash", "-c",
             "sleep 2; systemctl stop zara-telegram zara-discord "
             "zara-server zara-mcp"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # ── /reset ────────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern="/reset$"))
    @authorized
    async def reset_cmd(event):
        agent.memory.clear(event.chat_id)
        # 2026-07-31: agent.memory is the legacy v1 store, which the v2
        # Gateway (the sole responder for real chat text — see this repo's
        # CLAUDE.md "v1 kill") never reads. Clearing only that left the
        # actual live conversation state — gw.sessions[chat_id]._turns —
        # untouched, so /reset reported "Cleared" while the poisoned
        # in-memory buffer kept feeding the model. Drop the real session too
        # so the next message starts a genuinely fresh one.
        # 2026-12-08: dropping it was not enough, the next message reloaded
        # the same turns from disk. new_session() records where to cut.
        if _gateway_ref is not None:
            _gateway_ref.new_session(event.chat_id)
        await event.reply("🗑️ Cleared")

    # ── /schedule ─────────────────────────────────────────────────────────────
    # Usage: /schedule
    #        /schedule delete <id>
    #        /schedule every 3h <message/command>
    @client.on(events.NewMessage(pattern=r"/schedule ?(.*)"))
    @authorized
    async def schedule_cmd(event):
        import re
        arg = event.pattern_match.group(1).strip()
        
        # Scenario A: View Schedules
        if not arg:
            schedules = agent.memory.get_schedules()
            if not schedules:
                await event.reply("📅 **Routine Scheduler**: No tasks registered yet.")
                return
            lines = ["📅 **Zara Active Routines & Schedules**:", ""]
            for s in schedules:
                lines.append(f"• `[{s['id']}]` **{s['cron_expression']}** ➡️ *{s['message']}* (Last run: `{s['last_run'] or 'Never'}`)")
            await event.reply("\n".join(lines))
            return
            
        # Scenario B: Delete Schedule
        if arg.startswith("delete "):
            try:
                sid = int(arg.replace("delete ", "").strip())
                ok = agent.memory.delete_schedule(sid)
                if ok:
                    await event.reply(f"✅ Route schedule `[{sid}]` deleted successfully.")
                else:
                    await event.reply(f"❌ Schedule `[{sid}]` not found.")
            except Exception as e:
                await event.reply(f"❌ Delete failed: {e}")
            return
            
        # Scenario C: Add Schedule
        match = re.match(r"(every \d+[smhd]) (.+)", arg, re.IGNORECASE)
        if match:
            cron_expr = match.group(1).strip().lower()
            message = match.group(2).strip()
            try:
                sid = agent.memory.add_schedule(event.chat_id, cron_expr, message)
                await event.reply(f"✅ **Routine Schedule Created!**\n• ID: `[{sid}]`\n• Interval: `{cron_expr}`\n• Task: *{message}*")
            except Exception as e:
                await event.reply(f"❌ Failed to create schedule: {e}")
        else:
            await event.reply(
                "❌ **Invalid Schedule Usage**\n"
                "• **View**: `/schedule`\n"
                "• **Add**: `/schedule every 30m /system_checkup` or `/schedule every 2h Reminder to stretch`\n"
                "• **Delete**: `/schedule delete <id>`"
            )
        return

    # ── /purge ────────────────────────────────────────────────────────────────
    # Usage: /purge
    #        /purge 20
    @client.on(events.NewMessage(pattern=r"/purge ?(\d*)"))
    @authorized
    async def purge_cmd(event):
        limit_str = event.pattern_match.group(1).strip()
        limit = int(limit_str) if limit_str else 10
        if limit <= 0 or limit > 100:
            await event.reply("❌ Limit must be between 1 and 100.")
            return
            
        status_msg = await event.reply(f"🧹 Purging last {limit} messages from Telegram chat...")
        try:
            # 1. Fetch recent messages
            messages = await client.get_messages(event.chat_id, limit=limit + 1)
            msg_ids = [m.id for m in messages if m.id != status_msg.id]
            
            # 2. Delete from Telegram
            if msg_ids:
                await client.delete_messages(event.chat_id, msg_ids)
                
            await status_msg.edit(f"✅ **Purge Completed!**\n• Telegram messages removed: `{len(msg_ids)}` (Local database memory preserved)")
            # Auto delete status message after 4 seconds
            await asyncio.sleep(4)
            await status_msg.delete()
        except Exception as e:
            await status_msg.edit(f"❌ Purge failed: {e}")
        return

    # ── /dream ────────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern="/dream$"))
    @authorized
    async def dream_cmd(event):
        await event.reply("🌙 **Initiating manual Cognitive Reflection ('Dreaming') loop...**\nProcessing log telemetry and conversation dynamics...")
        from proactive import DreamingLoop
        dl = DreamingLoop(agent.memory)
        ref, insight = await dl.perform_dream(event.chat_id, manual=True)
        if ref:
            await event.reply(
                f"🌙 **Zara's Dream Consolidated!**\n\n"
                f"🧠 **Morning Reflection Summary**:\n{ref}\n\n"
                f"🩺 **System Insights**:\n{insight}"
            )
        else:
            await event.reply("❌ Dreaming consolidation failed. Check logs for details.")

    # ── /evolution ────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern="/evolution"))
    @authorized
    async def evolution_cmd(event):
        genes = agent.evolver.get_genealogy()
        if not genes:
            await event.reply("🧬 No evolved genes yet.")
            return
        lines = ["🧬 **Evolution Status**", ""]
        for g in genes[:10]:
            champ = "👑" if g["champion"] else "  "
            lines.append(
                f"{champ} `{g['gene'][:8]}` {g['tool']} | "
                f"Fit: {g['fitness']:.1f} | S:{g['success']} F:{g['fail']}"
            )
        await event.reply("\n".join(lines))

    # ── /genealogy ────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/genealogy ?(.*)"))
    @authorized
    async def genealogy_cmd(event):
        tool_name = event.pattern_match.group(1).strip() or None
        genes     = agent.evolver.get_genealogy(tool_name)
        if not genes:
            await event.reply(f"No evolution history for {tool_name or 'any tool'}")
            return
        lines = [f"🌳 **Genealogy** {f'for {tool_name}' if tool_name else ''}", ""]
        for g in genes:
            status = "👑 CHAMPION" if g["champion"] else "Ancestor"
            lines.append(
                f"`{g['gene'][:8]}` | {status} | "
                f"Fit: {g['fitness']:.1f} | S:{g['success']} F:{g['fail']}"
            )
        await event.reply("\n".join(lines))

    # ── /reset_evolution ──────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/reset_evolution ?(.*)"))
    @authorized
    async def reset_evolution_cmd(event):
        tool_name = event.pattern_match.group(1).strip()
        if not tool_name:
            await event.reply("Usage: /reset_evolution <tool_name>")
            return
        agent.evolver.reset_tool(tool_name)
        await event.reply(f"🗑️ Reset evolution for `{tool_name}`.")

    # ── /history ──────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/history ?(.*)"))
    @authorized
    async def history_cmd(event):
        args  = event.pattern_match.group(1).strip()
        limit = int(args) if args.isdigit() else 10
        msgs  = agent.memory.get(event.chat_id, limit=limit)
        if not msgs:
            await event.reply("No history yet.")
            return
        lines = []
        for m in msgs:
            role = "You" if m["role"] == "user" else "Agent"
            lines.append(f"**{role}:** {m['content'][:200]}")
        await event.reply("\n\n".join(lines))

    # ── /memory ───────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/memory ?(.*)"))
    @authorized
    async def memory_cmd(event):
        args    = event.pattern_match.group(1).strip().split()
        chat_id = event.chat_id

        if args and args[0] == "set" and len(args) >= 3:
            agent.memory.upsert_fact(chat_id, args[1], " ".join(args[2:]), source="manual")
            await event.reply(f"✅ Fact saved: `{args[1]}`")
            return
        if args and args[0] == "del" and len(args) >= 2:
            agent.memory.delete_fact(chat_id, args[1])
            await event.reply(f"🗑️ Fact deleted: `{args[1]}`")
            return
        if args and args[0] == "clear":
            agent.memory.clear(chat_id)
            await event.reply("🗑️ All memory cleared.")
            return

        facts   = agent.memory.get_facts(chat_id)
        summary = agent.memory.get_latest_summary(chat_id)
        total   = agent.memory.count(chat_id)
        lines   = [f"🧠 **Memory** ({total} messages)\n"]

        if facts:
            lines.append("**Facts:**")
            for k, v in facts.items():
                lines.append(f"  • `{k}`: {v}")
        else:
            lines.append("No facts yet.")

        if summary:
            lines.append(f"\n**Summary:**\n{summary[:300]}")
        await event.reply("\n".join(lines))

    # ── /proactive ────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/proactive ?(.*)"))
    @authorized
    async def proactive_cmd(event):
        arg = event.pattern_match.group(1).strip()
        import core.config as config
        if arg == "on":
            config.set_proactive_enabled(True)   # persists across restarts
            await event.reply("✅ Proactive messaging ON")
        elif arg == "off":
            config.set_proactive_enabled(False)  # persists across restarts
            await event.reply("⏸️ Proactive messaging OFF")
        else:
            state = "ON ✅" if config.PROACTIVE_ENABLED else "OFF ⏸️"
            await event.reply(f"Proactive: {state}\nUse /proactive on | /proactive off")

    # ── /voice ────────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/voice ?(.*)"))
    @authorized
    async def voice_cmd(event):
        arg = event.pattern_match.group(1).strip().lower()
        import core.config as config
        if arg == "on":
            config.VOICE_REPLY = True
            await event.reply("🗣️ **Voice-to-Voice ON**: I will reply with voice notes to all of your messages!")
        elif arg == "off":
            config.VOICE_REPLY = False
            await event.reply("✍️ **Voice-to-Voice OFF**: I will reply with text messages by default.")
        elif arg == "friday" or arg == "test":
            import json
            from pathlib import Path
            voice_state_file = Path(config.DATA_DIR) / "zara_voice.json"
            voice_state_file.write_text(json.dumps({"voice": "en-IE-EmilyNeural"}))
            
            await event.reply(f"🗣️ **Friday Voice Active**: Synthesizing a high-fidelity cinematic confirmation note...")
            
            # Synthesize and send a quick voice verification note!
            from utils import VoiceHandler
            class MockEvent:
                def __init__(self, cid, client):
                    self.chat_id = cid
                    self.client = client
                    class MockMsg:
                        id = None
                    self.message = MockMsg()
            me = MockEvent(event.chat_id, client)
            await VoiceHandler.send_voice_reply(me, f"[TONE: calm] Hello boss, my custom vocal circuits have been perfectly calibrated. How does this sound?")
        else:
            state = "ON 🗣️" if config.VOICE_REPLY else "OFF ✍️"
            from utils import VoiceHandler
            active_v = VoiceHandler._detect_voice("Hello")
            voice_label = "CASUAL (en-US-AvaNeural)" if active_v == "en-US-AvaNeural" else "FRIDAY (en-IE-EmilyNeural)"
            msg = (
                f"🗣️ **Voice-to-Voice Controls**\n"
                f"Current Status: **{state}**\n"
                f"Active Voice: **{voice_label}**\n\n"
                "To optimize and test the voice notes, you can use:\n"
                "• `/voice on` — Enable automatic voice replies to all text messages.\n"
                "• `/voice off` — Disable voice replies and return to standard text.\n"
                "• `/voice test` / `/voice friday` — Run a diagnostic voice check using Friday's premium, low-pitched cadence."
            )
            await event.reply(msg)

    # ── /channel ──────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/channel ?(.*)"))
    @authorized
    async def channel_cmd(event):
        arg = event.pattern_match.group(1).strip().lower()
        if arg == "on":
            _channel_monitor.toggle(True)
            await event.reply("✅ @PythonHub monitor ON")
        elif arg == "off":
            _channel_monitor.toggle(False)
            await event.reply("⏸️ @PythonHub monitor OFF")
        else:
            status = "ON ✅" if _channel_monitor.enabled else "OFF ⏸️"
            await event.reply(
                f"📡 @PythonHub Monitor: {status}\n"
                "Usage: /channel on | /channel off"
            )

    # ── /tools ────────────────────────────────────────────────────────────────
    # Shows all registered tools split into builtin vs custom.
    # Usage: /tools         → all
    #        /tools custom  → only dynamically created tools
    #        /tools builtin → only native tools
    @client.on(events.NewMessage(pattern=r"/tools ?(.*)"))
    @authorized
    async def tools_cmd(event):
        import legacy.agent as agent_mod
        filt = event.pattern_match.group(1).strip().lower() or "all"
        if filt not in ("all", "custom", "builtin"):
            filt = "all"

        # Separate native tools (defined in _define_tools) from registry tools
        native_names = {
            t["function"]["name"]
            for t in agent.tools
            if t["function"]["name"] not in agent_mod._TG_REGISTRY
        }
        tg_names     = set(agent_mod._TG_REGISTRY.keys())
        # After refresh, all tools in self.tools include both — separate properly:
        all_schema_names = {t["function"]["name"] for t in agent.tools}
        native_names  = all_schema_names - tg_names

        # Load custom tool names from tool_engine's runtime registry
        custom_names: set = set()
        try:
            from tools.tool_engine import _RUNTIME_TOOLS
            custom_names = set(_RUNTIME_TOOLS.keys())
        except ImportError:
            pass

        builtin_tg = tg_names - custom_names

        lines = ["🔧 **Tool Registry**\n"]

        if filt in ("all", "builtin"):
            lines.append(f"**Native ({len(native_names)})**")
            for n in sorted(native_names):
                lines.append(f"  `{n}`")
            lines.append(f"\n**Telegram built-in ({len(builtin_tg)})**")
            for n in sorted(builtin_tg):
                lines.append(f"  `{n}`")

        if filt in ("all", "custom"):
            lines.append(f"\n**Custom / designed ({len(custom_names)})**")
            if custom_names:
                for n in sorted(custom_names):
                    desc = agent_mod._TG_REGISTRY.get(n, {}).get("description", "")
                    short = desc.splitlines()[0][:60] if desc else ""
                    lines.append(f"  `{n}` — {short}")
            else:
                lines.append("  (none yet — use /design to create one)")

        lines.append(f"\n**Total: {len(all_schema_names)}**")
        reply = "\n".join(lines)

        # Telegram message limit
        if len(reply) > 4000:
            reply = reply[:4000] + "\n…"
        await event.reply(reply)

    # ── /design ───────────────────────────────────────────────────────────────
    # Shortcut to design_tool without going through the LLM.
    # Usage: /design my_tool_name | Plain English description of what it does
    #        /design my_tool_name | Description | param1 (type), param2? (type)
    @client.on(events.NewMessage(pattern=r"/design (.+)"))
    @authorized
    async def design_cmd(event):
        import legacy.agent as agent_mod
        raw  = event.pattern_match.group(1).strip()
        # Split on first ' | '
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 2:
            await event.reply(
                "Usage: `/design tool_name | Description of what it does`\n"
                "Optional: `| param1 (type), param2? (type)` as third segment"
            )
            return

        name        = parts[0].strip()
        description = parts[1].strip()
        schema_hint = parts[2].strip() if len(parts) > 2 else ""

        if "design_tool" not in agent_mod._TG_REGISTRY:
            await event.reply("❌ tool_engine not loaded. Check main.py logs.")
            return

        status_msg = await event.reply(f"🔧 Designing tool `{name}`…")
        result = await agent_mod._TG_REGISTRY["design_tool"]["fn"]({
            "name":        name,
            "description": description,
            "schema_hint": schema_hint,
            "persist":     True,
            "max_retries": 3,
        })

        if result.get("status") == "ok":
            agent.refresh_tool_schemas()
            code = result.get("data", {}).get("code", "")
            reply = (
                f"✅ Tool `{name}` created and registered!\n\n"
                f"**Code:**\n```python\n{code[:1500]}\n```"
            )
        else:
            reply = f"❌ Failed: {result.get('message', 'Unknown error')}"

        if len(reply) > 4000:
            reply = reply[:4000] + "\n…"
        await status_msg.edit(reply)

    # ── /fix_tool ─────────────────────────────────────────────────────────────
    # Usage: /fix_tool tool_name | Description of what's wrong
    @client.on(events.NewMessage(pattern=r"/fix_tool (.+)"))
    @authorized
    async def fix_tool_cmd(event):
        import legacy.agent as agent_mod
        raw   = event.pattern_match.group(1).strip()
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 2:
            await event.reply("Usage: `/fix_tool tool_name | Description of what's wrong`")
            return

        name    = parts[0].strip()
        problem = parts[1].strip()

        if "fix_tool" not in agent_mod._TG_REGISTRY:
            await event.reply("❌ tool_engine not loaded.")
            return

        status_msg = await event.reply(f"🔧 Fixing tool `{name}`…")
        result = await agent_mod._TG_REGISTRY["fix_tool"]["fn"]({
            "name":    name,
            "problem": problem,
            "persist": True,
        })

        if result.get("status") == "ok":
            agent.refresh_tool_schemas()
            code  = result.get("data", {}).get("code", "")
            reply = (
                f"✅ Tool `{name}` fixed!\n\n"
                f"**Updated code:**\n```python\n{code[:1500]}\n```"
            )
        else:
            reply = f"❌ Fix failed: {result.get('message', 'Unknown error')}"

        if len(reply) > 4000:
            reply = reply[:4000] + "\n…"
        await status_msg.edit(reply)

    # ── /agent ────────────────────────────────────────────────────────────────
    # Usage: /agent <subagent_name> <task>
    # Example: /agent job_hunter find Python jobs in Mumbai
    #          /agent gmail check unread emails
    #          /agent filesystem show file tree of ~/projects
    @client.on(events.NewMessage(pattern=r"/agent ?(.*)"))
    @authorized
    async def agent_cmd(event):
        import agents.subagent_base as subagent_base
        raw   = event.pattern_match.group(1).strip()
        parts = raw.split(" ", 1)
        if not raw or len(parts) < 2:
            agents = subagent_base.list_agents()
            lines  = ["🤖 **Sub-Agents**\nUsage: `/agent <name> <task>`\n"]
            for a in agents:
                lines.append(f"  • `{a['name']}` — {a['description']}")
            await event.reply("\n".join(lines))
            return

        agent_name = parts[0].strip()
        task       = parts[1].strip()
        status_msg = await event.reply(f"🤖 Running sub-agent `{agent_name}`...")

        result = await subagent_base.SubAgentRunner.run(
            agent_name, task, {}, event.chat_id
        )

        # Send any files the sub-agent produced
        import legacy.agent as agent_mod
        if result.files and agent_mod.telethon_client:
            for fpath in result.files:
                try:
                    await agent_mod.telethon_client.send_file(event.chat_id, fpath)
                except Exception:
                    pass

        reply = result.output[:4000] if result.output else "✅ Done"
        await status_msg.edit(reply)

    # ── /jobs ─────────────────────────────────────────────────────────────────
    # Usage: /jobs Python developer Mumbai
    #        /jobs AI engineer remote resume
    #        /jobs data scientist Bangalore all
    @client.on(events.NewMessage(pattern=r"/jobs ?(.*)"))
    @authorized
    async def jobs_cmd(event):
        import agents.subagent_base as subagent_base
        raw = event.pattern_match.group(1).strip()
        if not raw:
            await event.reply(
                "💼 **Job Hunter**\n"
                "Usage: `/jobs <role> [location] [action]`\n\n"
                "Actions: `search` | `resume` | `cover_letter` | `all`\n\n"
                "Examples:\n"
                "  `/jobs Python developer Mumbai`\n"
                "  `/jobs AI engineer remote resume`\n"
                "  `/jobs data scientist Bangalore all`\n\n"
                "Update your profile: `/jobprofile`"
            )
            return

        status_msg = await event.reply(f"🔍 Job hunting: `{raw}`...")
        result = await subagent_base.SubAgentRunner.run(
            "job_hunter", raw, {}, event.chat_id
        )

        import legacy.agent as agent_mod
        if result.files and agent_mod.telethon_client:
            for fpath in result.files:
                try:
                    await agent_mod.telethon_client.send_file(event.chat_id, fpath)
                except Exception:
                    pass

        reply = result.output[:4000] if result.output else "✅ Search complete"
        if len(result.output) > 4000:
            await status_msg.delete()
            for i in range(0, len(result.output), 4000):
                await event.respond(result.output[i:i+4000])
        else:
            await status_msg.edit(reply)

    # ── /jobprofile ───────────────────────────────────────────────────────────
    # Usage: /jobprofile
    #        /jobprofile set skills Python, FastAPI, Docker
    #        /jobprofile set title Senior Python Developer
    @client.on(events.NewMessage(pattern=r"/jobprofile ?(.*)"))
    @authorized
    async def jobprofile_cmd(event):
        from agents.job_agent import load_profile, save_profile
        args = event.pattern_match.group(1).strip().split(None, 2)

        if not args or args[0] != "set":
            profile = load_profile()
            lines = ["📋 **Your Job Profile**\n"]
            for k, v in profile.items():
                val = ", ".join(v) if isinstance(v, list) else str(v)
                lines.append(f"  `{k}`: {val}")
            lines.append("\n**Edit:** `/jobprofile set <field> <value>`")
            lines.append("Fields: name, title, experience, skills, education,")
            lines.append("        location, email, phone, summary, salary_range, work_type")
            await event.reply("\n".join(lines))
            return

        if len(args) < 3:
            await event.reply("Usage: `/jobprofile set <field> <value>`")
            return

        field = args[1].strip()
        value = args[2].strip()
        profile = load_profile()

        list_fields = ("skills", "target_roles", "target_locs")
        if field in list_fields:
            profile[field] = [v.strip() for v in value.split(",")]
        elif field in profile or True:
            profile[field] = value
        save_profile(profile)
        await event.reply(f"✅ Updated `{field}` in your job profile")

    # ── /gmail ────────────────────────────────────────────────────────────────
    # Usage: /gmail
    #        /gmail unread
    #        /gmail search naukri
    #        /gmail from notifications@linkedin.com
    @client.on(events.NewMessage(pattern=r"/gmail ?(.*)"))
    @authorized
    async def gmail_cmd(event):
        import agents.subagent_base as subagent_base
        raw = event.pattern_match.group(1).strip() or "summarise inbox"
        status_msg = await event.reply("📬 Checking Gmail...")

        result = await subagent_base.SubAgentRunner.run(
            "gmail", raw, {}, event.chat_id
        )

        reply = result.output[:4000] if result.output else "📭 Nothing to show"
        if len(result.output) > 4000:
            await status_msg.delete()
            for i in range(0, len(result.output), 4000):
                await event.respond(result.output[i:i+4000])
        else:
            await status_msg.edit(reply)

    # ── /run ──────────────────────────────────────────────────────────────────
    # Run Python code directly
    # Usage: /run print("hello")
    #        /run (multiline — paste code block)
    @client.on(events.NewMessage(pattern=r"/run (.+)"))
    @authorized
    async def run_cmd(event):
        from agents.filesystem_agent import run_python_sandbox
        code       = event.pattern_match.group(1).strip()
        # Strip markdown code fences if user wrapped the code
        code       = re.sub(r"^```python\s*|^```\s*|```$", "", code, flags=re.MULTILINE).strip()
        status_msg = await event.reply("🐍 Running...")

        import asyncio as _asyncio
        loop   = _asyncio.get_event_loop()
        result = await loop.run_in_executor(None, run_python_sandbox, code, 30)

        stdout    = result["stdout"] or ""
        stderr    = result["stderr"] or ""
        exit_code = result["exit_code"]
        output    = stdout
        if stderr:
            output += f"\n[stderr]\n{stderr}"
        if not output.strip():
            output = "(no output)"
        if len(output) > 3500:
            output = output[:3500] + "\n...(truncated)"

        await status_msg.edit(f"🐍 Exit {exit_code}:\n```\n{output}\n```")

    # ── /sendfile ─────────────────────────────────────────────────────────────
    # Usage: /sendfile /sdcard/Download/report.pdf
    #        /sendfile ~/projects/myapp.zip
    @client.on(events.NewMessage(pattern=r"/sendfile (.+)"))
    @authorized
    async def sendfile_cmd(event):
        import os
        from core.security import is_path_safe
        path = event.pattern_match.group(1).strip()
        path = os.path.expanduser(path)

        if not is_path_safe(path):
            await event.reply("❌ Path not in allowed directories")
            return
        if not os.path.exists(path):
            await event.reply(f"❌ File not found: `{path}`")
            return

        import legacy.agent as agent_mod
        status_msg = await event.reply(f"📤 Sending `{os.path.basename(path)}`...")
        try:
            await agent_mod.telethon_client.send_file(event.chat_id, path)
            await status_msg.delete()
        except Exception as e:
            await status_msg.edit(f"❌ Send failed: {e}")

    # ── /ytdl ─────────────────────────────────────────────────────────────────
    # Usage: /ytdl <url> [format]
    @client.on(events.NewMessage(pattern=r"/ytdl (https?://\S+)(?:\s+(mp3|mp4))?"))
    @authorized
    async def ytdl_cmd(event):
        import os
        url = event.pattern_match.group(1).strip()
        fmt = event.pattern_match.group(2)
        if not fmt:
            fmt = "mp4"
        else:
            fmt = fmt.strip().lower()

        status_msg = await event.reply(f"📥 **Downloading YouTube media...**\nURL: {url}\nFormat: `{fmt}`")
        try:
            result = await agent.ytdl(url, fmt)
            if result.startswith("__DOC__:"):
                _, rest  = result.split("__DOC__:", 1)
                parts    = rest.split("::", 1)
                fpath, cap = parts[0], (parts[1] if len(parts) > 1 else "")
                
                await status_msg.edit(f"📤 **Uploading download...**\nFile: `{os.path.basename(fpath)}`")
                import legacy.agent as agent_mod
                if agent_mod.telethon_client:
                    await agent_mod.telethon_client.send_file(event.chat_id, fpath, caption=cap or None)
                else:
                    await event.client.send_file(event.chat_id, fpath, caption=cap or None)
                await status_msg.delete()
            else:
                await status_msg.edit(result)
        except Exception as e:
            logger.error(f"Error in /ytdl command: {e}")
            await status_msg.edit(f"❌ Error: `{e}`")

    # ── /ytanalyze ────────────────────────────────────────────────────────────
    # Usage: /ytanalyze <url> [optional question]
    @client.on(events.NewMessage(pattern=r"/ytanalyze (https?://\S+)(?:\s+(.+))?"))
    @authorized
    async def ytanalyze_cmd(event):
        url = event.pattern_match.group(1).strip()
        query = event.pattern_match.group(2)
        if query:
            query = query.strip()
            status_msg = await event.reply(f"🧠 **Analyzing YouTube video...**\nURL: {url}\nQuestion: *\"{query}\"*")
        else:
            status_msg = await event.reply(f"🧠 **Summarizing YouTube video...**\nURL: {url}")
            
        try:
            analysis = await agent.yt_analyze(url, query)
            
            # Split output if it's too long
            if len(analysis) > 4000:
                await status_msg.delete()
                for i in range(0, len(analysis), 4000):
                    await event.respond(analysis[i:i+4000])
            else:
                await status_msg.edit(analysis)
        except Exception as e:
            logger.error(f"Error in /ytanalyze command: {e}")
            await status_msg.edit(f"❌ Analysis failed: `{e}`")

    # ── /git ──────────────────────────────────────────────────────────────────
    # Usage: /git <operation> [arguments...]
    # Example: /git status
    #          /git diff
    #          /git add .
    #          /git commit "fixed evolution engine"
    #          /git push
    @client.on(events.NewMessage(pattern=r"/git (.+)"))
    @authorized
    async def git_cmd(event):
        raw = event.pattern_match.group(1).strip()
        parts = raw.split(" ", 1)
        op = parts[0].lower()
        args = []
        if len(parts) > 1:
            import shlex
            try:
                args = shlex.split(parts[1])
            except Exception:
                args = parts[1].split()
                
        status_msg = await event.reply(f"🐙 Running git operation `{op}`...")
        try:
            result = await agent.git_operation(op, args)
            await status_msg.edit(result)
        except Exception as e:
            logger.error(f"Error in /git command: {e}")
            await status_msg.edit(f"❌ Git failed: `{e}`")

    # ── /mode ─────────────────────────────────────────────────────────────────
    # Usage: /mode <mode>.  The selectable list comes from
    # core.system_prompt.VALID_MODES (derived from _MODE_OVERLAYS) — do NOT
    # hardcode it here again.  A local copy is what made 'flirty' unreachable
    # from Telegram while it worked fine on Discord.
    @client.on(events.NewMessage(pattern=r"/mode ?(.*)"))
    @authorized
    async def mode_cmd(event):
        from core.system_prompt import VALID_MODES, valid_modes_str
        arg = event.pattern_match.group(1).strip().lower()

        from pathlib import Path
        from core.config import DATA_DIR
        mode_file = Path(DATA_DIR) / "zara_mode.json"

        if not arg:
            current_mode = "friday"
            if mode_file.exists():
                try:
                    import json
                    current_mode = json.loads(mode_file.read_text()).get("mode", "friday")
                except Exception:
                    pass
            await event.reply(f"🎭 **Current active mode**: `{current_mode}`\nAvailable modes: {valid_modes_str()}")
            return

        if arg not in VALID_MODES:
            await event.reply(f"❌ Invalid mode. Please choose one of: {valid_modes_str()}")
            return
            
        import json
        try:
            mode_data = {"mode": arg}
            mode_file.write_text(json.dumps(mode_data))
            
            import requests
            from core.config import ZARA_URL
            try:
                requests.post(f"{ZARA_URL}/api/mode", json={"mode": arg}, timeout=2)
            except Exception:
                pass
                
            await event.reply(f"🎭 **Mode switched successfully to**: `{arg.upper()}`")
        except Exception as e:
            logger.error(f"Failed to switch mode: {e}")
            await event.reply(f"❌ Failed to switch mode: `{e}`")

    # ── /filetree ─────────────────────────────────────────────────────────────
    # Usage: /filetree
    #        /filetree ~/projects
    #        /filetree /sdcard/Download 2
    @client.on(events.NewMessage(pattern=r"/filetree ?(.*)"))
    @authorized
    async def filetree_cmd(event):
        import os
        from agents.filesystem_agent import file_tree
        from core.security import is_path_safe
        args  = event.pattern_match.group(1).strip().split()
        path  = os.path.expanduser(args[0]) if args else os.path.expanduser("~")
        depth = int(args[1]) if len(args) > 1 and args[1].isdigit() else 3

        if not is_path_safe(path):
            await event.reply("❌ Path not allowed")
            return

        status_msg = await event.reply("📂 Building tree...")
        import asyncio as _asyncio
        tree = await _asyncio.get_event_loop().run_in_executor(
            None, file_tree, path, min(depth, 4), 100
        )
        reply = tree[:4000] if len(tree) > 4000 else tree
        await status_msg.edit(reply)

    # ── /search ───────────────────────────────────────────────────────────────
    # Usage: /search query
    @client.on(events.NewMessage(pattern=r"/search (.+)"))
    @authorized
    async def search_cmd(event):
        from utils.web_utils import web_search
        query = event.pattern_match.group(1).strip()
        status_msg = await event.reply(f"🔍 Searching: `{query}`...")
        
        import asyncio as _asyncio
        result = await _asyncio.get_event_loop().run_in_executor(
            None, web_search, query, 5
        )
        
        reply = result[:4000] if len(result) > 4000 else result
        await status_msg.edit(reply)

    # ── /fetch ────────────────────────────────────────────────────────────────
    # Usage: /fetch url [query]
    @client.on(events.NewMessage(pattern=r"/fetch ([^\s]+)(.*)"))
    @authorized
    async def fetch_cmd(event):
        from utils.web_utils import web_fetch
        url = event.pattern_match.group(1).strip()
        query = event.pattern_match.group(2).strip()
        status_msg = await event.reply(f"📖 Fetching: `{url}`...")
        
        import asyncio as _asyncio
        result = await _asyncio.get_event_loop().run_in_executor(
            None, web_fetch, url, query
        )
        
        # Split output if it's too long
        if len(result) > 4000:
            await status_msg.delete()
            for i in range(0, len(result), 4000):
                await event.respond(result[i:i+4000])
        else:
            await status_msg.edit(result)

    # ── /ask ──────────────────────────────────────────────────────────────────
    # Usage: /ask query
    @client.on(events.NewMessage(pattern=r"/ask (.+)"))
    @authorized
    async def ask_cmd(event):
        from utils.web_utils import perplexity_search
        query = event.pattern_match.group(1).strip()
        status_msg = await event.reply("🔍 Generating cited answer...")
        
        import asyncio as _asyncio
        result = await _asyncio.get_event_loop().run_in_executor(
            None, perplexity_search, query, 3
        )
        
        # Split output if it's too long
        if len(result) > 4000:
            await status_msg.delete()
            for i in range(0, len(result), 4000):
                await event.respond(result[i:i+4000])
        else:
            await status_msg.edit(result)

    # ── /ocr ──────────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/ocr$"))
    @authorized
    async def ocr_cmd(event):
        # Must be used as a reply to a photo or image document
        if not event.is_reply:
            await event.reply("⚠️ Please use `/ocr` as a reply to a photo or image file.")
            return
            
        reply_msg = await event.get_reply_message()
        if not reply_msg:
            await event.reply("⚠️ Failed to retrieve the message you replied to.")
            return
            
        # Check if the replied message contains a photo or image document
        is_photo = getattr(reply_msg, 'photo', None) is not None
        is_img_doc = False
        if getattr(reply_msg, 'document', None):
            fname = reply_msg.file.name or ""
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                is_img_doc = True
                
        if not (is_photo or is_img_doc):
            await event.reply("⚠️ The message you replied to is not a photo or an image document.")
            return
            
        status_msg = await event.reply("⏳ **Reading image with OCR.space API...**")
        
        try:
            import os
            ext = ".jpg"
            if is_img_doc:
                ext = Path(reply_msg.file.name).suffix
                
            safe_name = f"ocr_cmd_{int(time.time())}{ext}"
            dl_dir = Path(os.path.expanduser("~")) / "zara_uploads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            path = dl_dir / safe_name
            
            await reply_msg.download_media(str(path))
            
            from utils import ocr_image_file
            extracted = ocr_image_file(str(path))
            
            # Clean up image file
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            
            if extracted and not extracted.startswith("Error:"):
                # Wrap text nicely
                output = f"📋 **OCR Extracted Text**:\n\n```{extracted}```"
                
                # Split output if it's too long
                if len(output) > 4000:
                    await status_msg.delete()
                    for i in range(0, len(output), 4000):
                        await event.respond(output[i:i+4000])
                else:
                    await status_msg.edit(output)
            else:
                await status_msg.edit(f"⚠️ **OCR Scan Failed or Empty**:\n`{extracted}`")
                
        except Exception as e:
            logger.error(f"Error executing /ocr command: {e}")
            await status_msg.edit(f"❌ OCR Command Error: `{e}`")

    # ── /evaluate ─────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/evaluate$"))
    @authorized
    async def evaluate_cmd(event):
        status_msg = await event.reply("🔬 **Running Dr. Cameron Wolfe's AI Agent Evaluation...**\nSimulating 5 test scenarios, recording trajectories, and querying LLM-as-a-Judge...")
        try:
            from agents.agent_evaluator import evaluate_agent
            summary = await evaluate_agent()
            
            # Send detailed scorecard summary
            await status_msg.edit(summary)
            
            # Send the complete report markdown file
            from pathlib import Path
            from core.config import DATA_DIR
            report_file = Path(DATA_DIR) / "zara_agent_evaluation_report.md"
            if report_file.exists():
                await event.client.send_file(
                    event.chat_id,
                    str(report_file),
                    caption="📄 Full AI Agent Evaluation Report (Dr. Cameron Wolfe Framework)"
                )
        except Exception as e:
            logger.error(f"Error during agent evaluation: {e}")
            await status_msg.edit(f"❌ Evaluation Error: `{e}`")

    # ── /checkup ──────────────────────────────────────────────────────────────
    @client.on(events.NewMessage(pattern=r"/checkup"))
    @authorized
    async def checkup_cmd(event):
        status_msg = await event.reply("🩺 **Initiating System Checkup...**\nChecking services and active loops.")
        
        report = []
        
        # 1. Ollama status
        import requests
        from core.config import OLLAMA_URL, MODEL
        try:
            r = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=3)
            models = [m["name"] for m in r.json().get("models", [])]
            if MODEL in models:
                report.append(f"🧠 **Ollama LLM**: ✅ Running (`{MODEL}` loaded)")
            else:
                report.append(f"🧠 **Ollama LLM**: ⚠️ Running (Model `{MODEL}` missing)")
        except Exception as e:
            report.append(f"🧠 **Ollama LLM**: ❌ Offline ({str(e)})")
            
        # 2. PWA Dashboard (zara_server.py)
        from core.config import ZARA_URL
        try:
            r = requests.get(f"{ZARA_URL}/ping", timeout=2)
            d = r.json()
            report.append(f"🎛️ **Zara Dashboard**: ✅ Online (Active mode: `{d.get('mode', 'unknown')}`)")
        except Exception:
            report.append(f"🎛️ **Zara Dashboard**: ❌ Offline (Port 8090 unreachable)\n👉 *Try:* `/startsystem dashboard` to run it.")

        # 3. Webhook server check (Port 8080)
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.5)
            s.connect(("127.0.0.1", 8080))
            s.close()
            report.append("🔌 **Webhook Server (Port 8080)**: ✅ Online")
        except Exception:
            report.append("🔌 **Webhook Server (Port 8080)**: ❌ Offline")

        # 4. Proactive loop check
        from proactive import PROACTIVE_ENABLED
        report.append(f"💬 **Proactive Messaging**: {'✅ Enabled' if PROACTIVE_ENABLED else '💤 Disabled'}")

        # 5. Database check
        from pathlib import Path
        from core.config import MEMORY_DIR
        db_path = Path(MEMORY_DIR) / "memory.db"
        if db_path.exists():
            size_kb = db_path.stat().st_size // 1024
            msg_count = agent.memory.count(event.chat_id)
            report.append(f"💾 **SQLite Memory DB**: ✅ {size_kb} KB ({msg_count} conversations)")
        else:
            report.append("💾 **SQLite Memory DB**: ❌ DB file missing")

        # 6. Sub-agents check
        import agents.subagent_base as subagent_mod
        subagent_list = subagent_mod.list_agents()
        sub_names = ", ".join(a["name"] for a in subagent_list)
        report.append(f"🤖 **Sub-agents**: ✅ {len(subagent_list)} loaded ({sub_names})")

        # 7. Cloudflare Tunnel check
        import os
        import subprocess
        try:
            r = subprocess.run("pgrep -f cloudflared", shell=True, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                report.append("🌐 **Cloudflare Tunnel**: ✅ Active")
            else:
                report.append("🌐 **Cloudflare Tunnel**: ❌ Offline\n👉 *Try:* `/startsystem tunnel` to boot it.")
        except Exception:
            report.append("🌐 **Cloudflare Tunnel**: ⚠️ Unable to verify status")

        final_report = "🩺 **System Checkup Complete**\n\n" + "\n\n".join(report)
        await status_msg.edit(final_report)

    # ── /startsystem ──────────────────────────────────────────────────────────
    # Usage: /startsystem dashboard|tunnel
    @client.on(events.NewMessage(pattern=r"/startsystem ?(.*)"))
    @authorized
    async def startsystem_cmd(event):
        sys_name = event.pattern_match.group(1).strip().lower()
        if not sys_name:
            await event.reply("Usage: `/startsystem dashboard` or `/startsystem tunnel`")
            return
            
        import subprocess
        if sys_name in ("dashboard", "server", "zara"):
            # Check if already running
            r = subprocess.run("pgrep -f zara_server.py", shell=True, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                await event.reply("🎛️ **Zara Dashboard** is already running!")
                return
            
            # Start it
            subprocess.Popen(
                "source ~/.agent_env && nohup python zara_server.py > bot_data/zara_server_nohup.log 2>&1 &",
                shell=True, executable="/bin/bash"
            )
            await event.reply("🚀 **Zara Dashboard** starting up in background...\nRun `/checkup` in 3 seconds to verify!")
            
        elif sys_name in ("tunnel", "cloudflare"):
            # Check if already running
            r = subprocess.run("pgrep -f cloudflared", shell=True, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                await event.reply("🌐 **Cloudflare Tunnel** is already active!")
                return
                
            # Start CF tunnel
            subprocess.Popen(
                "nohup cloudflared tunnel run agent > /dev/null 2>&1 &",
                shell=True
            )
            await event.reply("🚀 **Cloudflare Tunnel** starting up...\nRun `/checkup` in 3 seconds to verify!")
            
        else:
            await event.reply(f"❌ Unknown system: `{sys_name}`. Available: `dashboard`, `tunnel`")

    # ── /ecc ──────────────────────────────────────────────────────────────────
    # Usage: /ecc
    #        /ecc rules
    #        /ecc skills [search_term]
    #        /ecc consult <skill_name>
    #        /ecc scan [path]
    @client.on(events.NewMessage(pattern=r"/ecc ?(.*)"))
    @authorized
    async def ecc_cmd(event):
        import os
        raw = event.pattern_match.group(1).strip()
        
        # Locate ECC directory
        paths_to_try = [
            os.path.expanduser("~/ECC"),
            os.path.join(os.path.dirname(__file__), "ECC"),
            os.path.join(os.path.dirname(__file__), "files", "ECC"),
            "./ECC"
        ]
        ecc_path = None
        for p in paths_to_try:
            if os.path.exists(p) and os.path.isdir(p):
                ecc_path = p
                break
                
        if not ecc_path:
            await event.reply("❌ **ECC System Not Found**\nCould not locate `~/ECC` directory.")
            return

        if not raw:
            # Stats & Overview
            agents_count = len(os.listdir(os.path.join(ecc_path, "agents"))) if os.path.exists(os.path.join(ecc_path, "agents")) else 63
            skills_count = len(os.listdir(os.path.join(ecc_path, "skills"))) if os.path.exists(os.path.join(ecc_path, "skills")) else 249
            rules_py_count = len(os.listdir(os.path.join(ecc_path, "rules", "python"))) if os.path.exists(os.path.join(ecc_path, "rules", "python")) else 6
            rules_common_count = len(os.listdir(os.path.join(ecc_path, "rules", "common"))) if os.path.exists(os.path.join(ecc_path, "rules", "common")) else 10
            
            await event.reply(
                f"🛡️ **ZARA ECC System Dashboard**\n\n"
                f"• **Agents loaded**: `{agents_count}`\n"
                f"• **Skills loaded**: `{skills_count}`\n"
                f"• **Python Rules**: `{rules_py_count}`\n"
                f"• **Core Engineering Rules**: `{rules_common_count}`\n\n"
                f"**Usage:**\n"
                f"  `/ecc rules` — View active programming guidelines\n"
                f"  `/ecc skills [query]` — List/search 249 software skills\n"
                f"  `/ecc consult <skill_name>` — Read skill in-depth\n"
                f"  `/ecc scan [file_or_dir]` — Audit code security & quality"
            )
            return

        parts = raw.split(" ", 1)
        subcmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if subcmd == "rules":
            status_msg = await event.reply("📖 **Loading active rules...**")
            from core.system_prompt import load_ecc_rules
            rules = load_ecc_rules()
            if not rules.strip():
                await status_msg.edit("⚠️ No rules found or load failed.")
                return
            
            if len(rules) > 4000:
                await status_msg.delete()
                for i in range(0, len(rules), 4000):
                    await event.respond(rules[i:i+4000])
            else:
                await status_msg.edit(rules)

        elif subcmd == "skills":
            skills_dir = os.path.join(ecc_path, "skills")
            if not os.path.exists(skills_dir):
                await event.reply("❌ Skills directory missing.")
                return
            
            skills = sorted(os.listdir(skills_dir))
            if arg:
                skills = [s for s in skills if arg.lower() in s.lower()]
                title = f"🔍 **ECC Skills matching '{arg}' ({len(skills)})**:"
            else:
                title = f"📚 **ECC Skills Library ({len(skills)})**:"
                
            if not skills:
                await event.reply(f"❌ No skills found matching `{arg}`.")
                return
                
            lines = [title, ""]
            for s in skills[:60]:
                lines.append(f"  • `{s}`")
            if len(skills) > 60:
                lines.append(f"\n...and {len(skills) - 60} more. Search with `/ecc skills <keyword>`.")
                
            await event.reply("\n".join(lines))

        elif subcmd == "consult":
            if not arg:
                await event.reply("Usage: `/ecc consult <skill_name>`\nExample: `/ecc consult api-design`")
                return
                
            skills_dir = os.path.join(ecc_path, "skills")
            skill_path = os.path.join(skills_dir, arg)
            if not os.path.exists(skill_path):
                # Try partial match
                matches = [s for s in os.listdir(skills_dir) if arg.lower() in s.lower()]
                if matches:
                    await event.reply(f"❌ Skill `{arg}` not found. Did you mean:\n" + "\n".join(f"  • `{m}`" for m in matches[:5]))
                else:
                    await event.reply(f"❌ Skill `{arg}` not found.")
                return
                
            skill_file = os.path.join(skill_path, "SKILL.md")
            if not os.path.exists(skill_file):
                await event.reply(f"⚠️ Skill `{arg}` exists but has no `SKILL.md`.")
                return
                
            status_msg = await event.reply(f"📖 **Consulting skill `{arg}`...**")
            try:
                with open(skill_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                header = f"📚 **ECC Skill: {arg.upper()}**\n\n"
                full_text = header + content
                
                if len(full_text) > 4000:
                    await status_msg.delete()
                    for i in range(0, len(full_text), 4000):
                        await event.respond(full_text[i:i+4000])
                else:
                    await status_msg.edit(full_text)
            except Exception as e:
                await status_msg.edit(f"❌ Error reading skill: `{e}`")

        elif subcmd == "scan":
            scan_path = arg or "."
            scan_path = os.path.expanduser(scan_path)
            
            if not os.path.exists(scan_path):
                await event.reply(f"❌ Path `{scan_path}` does not exist.")
                return
                
            status_msg = await event.reply(f"🩺 **Scanning `{os.path.basename(os.path.abspath(scan_path))}` against ECC standards...**")
            
            report = [f"🛡️ **ECC Code Quality & Security Audit**", f"Target: `{scan_path}`", ""]
            
            py_files = []
            if os.path.isdir(scan_path):
                for root, _, files in os.walk(scan_path):
                    if "ECC" in root or ".git" in root or "bot_data" in root:
                        continue
                    for f in files:
                        if f.endswith(".py"):
                            py_files.append(os.path.join(root, f))
            elif scan_path.endswith(".py"):
                py_files.append(scan_path)
                
            if not py_files:
                await status_msg.edit("⚠️ No Python files found to scan.")
                return
                
            pep8_issues = 0
            sec_issues = 0
            type_hints_missing = 0
            
            for fpath in py_files[:10]:
                rel_path = os.path.relpath(fpath, scan_path) if os.path.isdir(scan_path) else os.path.basename(fpath)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        
                    file_has_type_hints = False
                    for idx, line in enumerate(lines):
                        if "eval(" in line or "exec(" in line or "subprocess.Popen" in line or "os.system" in line:
                            if "sanitize_command" not in line and "is_path_safe" not in line and "# safe" not in line:
                                report.append(f"  ⚠️ **Security** in `{rel_path}:L{idx+1}`: Dynamic system execution detected.")
                                sec_issues += 1
                        if "password =" in line.lower() or "secret =" in line.lower() or "token =" in line.lower():
                            if "env" not in line.lower() and "get(" not in line.lower() and "None" not in line:
                                report.append(f"  ⚠️ **Security** in `{rel_path}:L{idx+1}`: Potential hardcoded secret or token.")
                                sec_issues += 1
                        if "def " in line and ":" in line:
                            if "->" in line or any(t in line for t in [": str", ": int", ": bool", ": list", ": dict", ": float", "None"]):
                                file_has_type_hints = True
                                
                    if not file_has_type_hints and len(lines) > 10:
                        report.append(f"  💡 **Style** in `{rel_path}`: Missing type annotations on key functions.")
                        type_hints_missing += 1
                except Exception:
                    pass
                    
            total_checked = min(len(py_files), 10)
            report.append("")
            report.append(f"📈 **Summary** (Checked {total_checked}/{len(py_files)} files):")
            report.append(f"  • Security Warnings: `{sec_issues}`")
            report.append(f"  • PEP8 Heuristic Warnings: `{pep8_issues}`")
            report.append(f"  • Styling Alerts: `{type_hints_missing}`")
            
            if sec_issues == 0 and type_hints_missing == 0:
                report.append("\n👑 **ECC Grade: A+** — Code follows pristine security and styling standards!")
            elif sec_issues == 0:
                report.append("\n✅ **ECC Grade: B** — Functional and secure, but consider adding type annotations for robust static analysis.")
            else:
                report.append("\n⚠️ **ECC Grade: C** — Security vulnerabilities or dynamic execution alerts detected. Remediate immediately using skill: `security-review`.")
                
            await status_msg.edit("\n".join(report))
            
        else:
            await event.reply(f"❌ Unknown ECC subcommand: `{subcmd}`\nUse `/ecc` to view usage.")

    # ── private text messages (supporting links) ──────────────────────────────
    def _is_text_msg(e):
        if not (e.is_private and e.text and not e.text.startswith("/") and e.sender_id in ALLOWED_CHAT_IDS):
            return False
        try:
            if e.photo or e.document or e.voice or e.audio or e.video or e.gif or e.sticker:
                return False
        except Exception:
            if e.media:
                from telethon.tl.types import MessageMediaWebPage
                if not isinstance(e.media, MessageMediaWebPage):
                    return False
        return True

    async def _get_reply_context(event, client) -> str:
        """Fetch the text/media of the message being replied to and format it as context."""
        if not event.is_reply:
            return ""
        try:
            reply_msg = await event.get_reply_message()
            if not reply_msg:
                return ""
            
            me = await client.get_me()
            sender_label = "your previous message" if reply_msg.sender_id == me.id else "a past message"
            
            content_parts = []
            if reply_msg.text:
                content_parts.append(reply_msg.text)
                
            # Check for media types
            if getattr(reply_msg, 'sticker', None):
                emoji = ""
                if reply_msg.document and reply_msg.document.attributes:
                    from telethon.tl.types import DocumentAttributeSticker
                    for attr in reply_msg.document.attributes:
                        if isinstance(attr, DocumentAttributeSticker):
                            emoji = attr.alt or ""
                            break
                content_parts.append(f"[Sticker{f' ({emoji})' if emoji else ''}]")
            elif getattr(reply_msg, 'voice', None):
                content_parts.append("[Voice message]")
            elif getattr(reply_msg, 'audio', None):
                content_parts.append("[Audio message]")
            elif getattr(reply_msg, 'photo', None):
                content_parts.append("[Photo]")
            elif getattr(reply_msg, 'video', None):
                content_parts.append("[Video]")
            elif getattr(reply_msg, 'gif', None):
                content_parts.append("[GIF]")
            elif getattr(reply_msg, 'document', None):
                fname = reply_msg.file.name if (reply_msg.file and reply_msg.file.name) else "document"
                content_parts.append(f"[Document: {fname}]")
                
            content_desc = " ".join(content_parts).strip()
            if content_desc:
                return f"[Replying to {sender_label}: \"{content_desc}\"]\n"
        except Exception as e:
            logger.warning(f"Failed to fetch reply context: {e}")
        return ""

    async def _should_reply_in_chat(event, client) -> tuple[bool, str]:
        """
        Determines if we should reply to this message.
        - In private chat: always reply.
        - In group chat: only reply if they are replying to Zara.
        Returns (should_reply, reply_context).
        """
        if event.is_private:
            # Private chat: always reply
            reply_ctx = await _get_reply_context(event, client)
            return True, reply_ctx
            
        if event.chat_id == GROUP_ID:
            # Group chat: only reply if it's a reply to us
            if not event.is_reply:
                return False, ""
            try:
                reply_msg = await event.get_reply_message()
                if not reply_msg:
                    return False, ""
                me = await client.get_me()
                if reply_msg.sender_id == me.id:
                    reply_ctx = await _get_reply_context(event, client)
                    return True, reply_ctx
            except Exception as e:
                logger.warning(f"Error checking group reply context: {e}")
            return False, ""
            
        return False, ""

    @client.on(events.NewMessage(func=_is_text_msg))
    async def handle_text(event):
        import os
        # When v2 (gateway-integrated) is running, the gateway's sidecar
        # handler in main_v2.py is the primary responder.  The old
        # agent.py path becomes the fallback.  Set
        # ZARA_GATEWAY_PRIMARY=1 in env to enable.
        # v2 gateway is the sole responder — v1 free-form path is deprecated.
        if os.environ.get("ZARA_GATEWAY_PRIMARY", "1") == "1":
            return
        should_reply, reply_ctx = await _should_reply_in_chat(event, client)
        if not should_reply:
            return
        import core.config as config
        await agent.process_message(event, f"{reply_ctx}{event.text}", voice_reply=config.VOICE_REPLY)

    # ── sticker messages (multimodal vision support for private and group chats) 
    @client.on(events.NewMessage(
        func=lambda e: (e.is_private or e.chat_id == GROUP_ID) and getattr(e, 'sticker', None) and e.sender_id in ALLOWED_CHAT_IDS
    ))
    async def handle_sticker(event):
        should_reply, reply_ctx = await _should_reply_in_chat(event, client)
        if not should_reply:
            return
        try:
            import os
            # 1. Download sticker file to zara_uploads
            dl_dir = Path(os.path.expanduser("~")) / "zara_uploads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            webp_path = dl_dir / f"sticker_{ts}.webp"
            await event.download_media(str(webp_path))
            
            # 2. Extract emoji description
            emoji = ""
            if event.document and event.document.attributes:
                from telethon.tl.types import DocumentAttributeSticker
                for attr in event.document.attributes:
                    if isinstance(attr, DocumentAttributeSticker):
                        emoji = attr.alt or ""
                        break
            
            # 3. Get a still the vision model can actually read.
            png_path = dl_dir / f"sticker_{ts}.png"
            image_path = None
            _smime = (getattr(event.document, "mime_type", "") or "").lower()
            if _smime.startswith("video/"):
                # Video sticker (.webm): Pillow can't open it, so the old
                # code fed vision a broken byte and it misread the sticker
                # (e.g. "a chat message"). Grab a representative
                # frame with ffmpeg instead.
                try:
                    import subprocess
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(webp_path),
                         "-vf", "thumbnail", "-frames:v", "1", str(png_path)],
                        capture_output=True, timeout=20)
                    if png_path.exists() and png_path.stat().st_size > 0:
                        image_path = str(png_path)
                except Exception as fe:
                    logger.warning(f"sticker frame extract failed: {fe}")
                # No usable frame → react from the emoji alt.
            elif "tgsticker" in _smime:
                # Animated Lottie sticker (.tgs): render a middle frame.
                try:
                    from rlottie_python import LottieAnimation
                    _an = LottieAnimation.from_tgs(str(webp_path))
                    _an.save_frame(str(png_path),
                                   frame_num=max(0, _an.lottie_animation_get_totalframe() // 2))
                    if png_path.exists() and png_path.stat().st_size > 0:
                        image_path = str(png_path)
                except Exception as le:
                    logger.warning(f"tgs sticker render failed: {le}")
            else:
                # Static .webp sticker → Pillow to PNG.
                try:
                    from PIL import Image
                    with Image.open(webp_path) as im:
                        im.save(png_path, "PNG")
                    image_path = str(png_path)
                except Exception as ce:
                    logger.error(f"Failed to convert WebP sticker to PNG: {ce}")
                    image_path = str(webp_path)

            # Look at the sticker. The reply used to be built from the emoji
            # alone in persona chats, so she answered stickers she never saw.
            girl_chat = bool(gateway) and getattr(
                gateway.session_for(event.chat_id), "girl_chat", False)
            seen = ""
            if image_path and image_path.endswith(".png"):
                try:
                    from tools.video_tools import describe_image
                    seen = (await asyncio.wait_for(asyncio.to_thread(
                        describe_image, image_path,
                        "This is a chat sticker. In one or two short "
                        "sentences: who or what is on it, what expression or "
                        "action, and any text written on it. No preamble."), timeout=45) or "").strip()[:400]
                except Exception as ve:
                    logger.warning(f"sticker vision failed: {ve}")
            logger.info(f"sticker: chat {event.chat_id} mime={_smime} "
                        f"emoji={emoji!r} seen={len(seen)}c")
            _seen_txt = (f" What the sticker shows: {seen}" if seen else
                         " (You could not see the picture, only the emoji.)")

            # Owner doesn't want a visual essay every time he sends a sticker.
            # Treat it like a friend would: glance, react in ONE short, natural
            # line (or just a few words), and move on — don't describe or
            # analyse the sticker, don't send multiple messages about it.
            text = (
                f"{reply_ctx}[Owner sent a sticker (emoji: {emoji or '—'}).{_seen_txt} "
                f"Reply the way a friend would — ONE short, natural line in "
                f"Hinglish matching the sticker's vibe. Do NOT describe or "
                f"analyse the sticker. You MUST say actual words — never reply "
                f"with only an emoji or a bare 👍, that is lazy. If the sticker "
                f"is genuinely nothing, a quick real word (lol, accha, nice) "
                f"still beats a thumbs-up. Variety rules: never reuse a line you already sent earlier today (your recent lines are right there in your history), and skip the worn-out cliches - no dil-khush-ho-gaya, no dil-se, no aww-openers, no love/sweet sap. React like a real friend: mostly dry and specific to the sticker, occasionally warm - never sappy.]"
            )
            # The v1 agent below writes memory with no persona check, so a raw
            # chat's sticker goes through the gateway, which writes nothing.
            # What the sticker shows is already in the text above.
            if girl_chat:
                result = await gateway.handle_user_message(
                    event.chat_id, text, message_id=event.id,
                    suppress_delegation=True)
                _txt = (result.assistant_text or "").strip() or "❤️"
                _parts = []
                try:
                    from core import group_chat as _rg
                    _ss = gateway.session_for(event.chat_id)
                    _who = f"[sent a sticker {emoji}]"
                    if _rg.is_group(_ss):
                        _parts = _rg.split_group_reply(_txt)
                        if len(_parts) > 1:
                            _rg.record_turn(_who, _parts)
                    else:
                        _rg.record_turn(_who, [(_rg.solo_girl(_ss) or "zara", _txt)])
                except Exception:
                    _parts = []
                if len(_parts) > 1:
                    for _w, _b in _parts:
                        await event.respond(f"**{_w.title()}:** {_b}")
                        await asyncio.sleep(0.7)
                else:
                    await event.respond(_txt)
            else:
                await agent.process_message(event, text, image_path=image_path)
            
            # Cleanup temp files after a short delay
            async def cleanup():
                await asyncio.sleep(60)
                try:
                    if webp_path.exists():
                        webp_path.unlink()
                    if png_path.exists():
                        png_path.unlink()
                except Exception:
                    pass
            asyncio.create_task(cleanup())
            
        except Exception as e:
            logger.error(f"Sticker handler error: {e}", exc_info=True)

    # ── group messages ────────────────────────────────────────────────────────
    @client.on(events.NewMessage(chats=GROUP_ID))
    async def handle_group(event):
        import legacy.agent as agent_mod
        global _waiting_for_bruno
        if not event.text:
            return
        sender_id = event.sender_id
        text      = event.text.strip()

        if sender_id in ALLOWED_CHAT_IDS:
            # The v2 gateway answers group text too (main_v2._should_handle,
            # mention/reply gated). This handler was the one place that never
            # got the standdown every other path has, so a single group
            # message was answered twice -- once here, once by v2. Only the
            # Bruno branch below stays on v1; it drives a v1-only state
            # machine (_waiting_for_bruno) that the gateway knows nothing of.
            import os as _os
            if _os.environ.get("ZARA_GATEWAY_PRIMARY", "1") == "1":
                return
            should_reply, reply_ctx = await _should_reply_in_chat(event, client)
            if should_reply:
                import core.config as config
                await agent.process_message(event, f"[Group] {reply_ctx}{text}", voice_reply=config.VOICE_REPLY)
            return

        BRUNO_BOT_ID = 123456782
        if sender_id == BRUNO_BOT_ID and agent_mod._waiting_for_bruno:
            agent_mod._waiting_for_bruno = False
            await agent.process_message(event, f"[Bruno replied] {text}")

    # ── document uploads ──────────────────────────────────────────────────────
    def _is_doc_msg(e):
        if not ((e.is_private or e.chat_id == GROUP_ID) and e.document and e.sender_id in ALLOWED_CHAT_IDS):
            return False
        if e.voice:
            return False
        # Videos/gifs are handled by the v2 gateway_video_path (frame
        # vision). Skip them here so they aren't double-handled.
        import os as _os
        if (_os.environ.get("ZARA_GATEWAY_PRIMARY", "1") == "1"
                and (getattr(e, "video", None) or getattr(e, "gif", None)
                     or (getattr(e.document, "mime_type", "") or "").startswith("video/"))):
            return False
        # Avoid stickers
        try:
            from telethon.tl.types import DocumentAttributeSticker
            if any(isinstance(attr, DocumentAttributeSticker) for attr in e.document.attributes):
                return False
        except Exception:
            pass
        return True

    @client.on(events.NewMessage(func=_is_doc_msg))
    async def handle_doc(event):
        should_reply, reply_ctx = await _should_reply_in_chat(event, client)
        if not should_reply:
            return
        try:
            import os
            import core.config as config
            fname     = event.file.name or "file"
            safe_name = re.sub(r"[^\w\-\.]", "_", fname)
            dl_dir    = Path(os.path.expanduser("~")) / "zara_uploads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            path = dl_dir / safe_name
            await event.download_media(str(path))
            size_kb = path.stat().st_size // 1024

            # Audio files: gemma4:31b-cloud is NOT an audio model — handing it
            # a path to a .mp3/.m4a/etc just makes it hallucinate. Route audio
            # through STT (Vosk) and feed the TRANSCRIPT instead, same as a
            # voice note. (voice notes are caught earlier by handle_voice;
            # this covers audio sent as a *document*.)
            _mime = (getattr(event.document, "mime_type", "") or "").lower()
            _is_audio = _mime.startswith("audio/") or safe_name.lower().endswith(
                (".mp3", ".m4a", ".ogg", ".oga", ".wav", ".flac", ".aac", ".opus"))
            if _is_audio:
                transcript = ""
                try:
                    transcript = VoiceHandler.transcribe(path)
                except Exception as te:
                    logger.warning(f"audio-doc transcribe failed: {te}")
                if transcript and transcript.strip():
                    await agent.process_message(
                        event, f"{reply_ctx}[Audio]: {transcript.strip()}",
                        voice_reply=config.VOICE_REPLY)
                else:
                    await event.reply("❌ Couldn't transcribe that audio. Send it as text?")
                return

            text = f"{reply_ctx}[File received: {safe_name} ({size_kb}KB) saved to {path}]"
            if safe_name.lower().endswith(".pdf"):
                extracted = extract_pdf_text(str(path))
                if extracted and not extracted.startswith("Error extracting PDF"):
                    text += f"\n\n[PDF Content]:\n{extracted}"
                else:
                    text += f"\n\n[PDF content extraction failed or empty: {extracted}]"
            elif safe_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                from utils import ocr_image_file
                extracted = ocr_image_file(str(path))
                if extracted and not extracted.startswith("Error:"):
                    text += f"\n\n[Extracted text from attached image via OCR]:\n{extracted}"
                else:
                    text += f"\n\n[OCR image scan failed or empty: {extracted}]"
            
            await agent.process_message(event, text)
        except Exception as e:
            await event.reply(f"❌ File error: {e}")

    # ── voice messages ────────────────────────────────────────────────────────
    @client.on(events.NewMessage(
        func=lambda e: (e.is_private or e.chat_id == GROUP_ID) and e.voice and e.sender_id in ALLOWED_CHAT_IDS
    ))
    async def handle_voice(event):
        # When the v2 gateway is primary it owns voice notes
        # (main_v2.gateway_voice_path). Returning early here prevents the
        # old v1 path from ALSO firing on the same voice note — they were
        # double-handling, which is why voice "didn't work" in v2.
        import os as _os
        if _os.environ.get("ZARA_GATEWAY_PRIMARY", "1") == "1":
            return
        should_reply, reply_ctx = await _should_reply_in_chat(event, client)
        if not should_reply:
            return
        try:
            VOICE_DIR.mkdir(parents=True, exist_ok=True)
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
            ogg_path = VOICE_DIR / f"voice_{ts}.ogg"
            await event.download_media(str(ogg_path))
            transcript = VoiceHandler.transcribe(ogg_path)
            if transcript:
                await agent.process_message(event, f"{reply_ctx}[Voice]: {transcript}", voice_reply=True)
            else:
                await event.reply("❌ Couldn't transcribe. Please resend as text.")
        except Exception as e:
            await event.reply(f"❌ Voice error: {e}")

    # ── photo uploads (supporting automated OCR.space scanning) ───────────────
    def _is_photo_msg(e):
        try:
            if getattr(e, 'media', None):
                from telethon.tl.types import MessageMediaWebPage
                if isinstance(e.media, MessageMediaWebPage):
                    return False
        except Exception:
            pass
        return (e.is_private or e.chat_id == GROUP_ID) and e.photo and e.sender_id in ALLOWED_CHAT_IDS

    @client.on(events.NewMessage(func=_is_photo_msg))
    async def handle_photo(event):
        # The v2 gateway owns photos (main_v2.gateway_photo_path), the same
        # arrangement voice and video use. Without this both handlers fire on
        # one image and Owner gets two replies.
        #
        # 2026-07-30: was DM-only while the v2 path was new. It now covers
        # groups too (mention/reply gated, matching _should_handle), so this
        # stands down for every photo Zara would actually answer. A group
        # photo that does NOT mention her reaches neither handler, which is
        # the intent -- she should not react to every image in a group.
        import os as _os
        if _os.environ.get("ZARA_GATEWAY_PRIMARY", "1") == "1":
            return
        should_reply, reply_ctx = await _should_reply_in_chat(event, client)
        if not should_reply:
            return
        try:
            import os
            # Use a generic safe name for download
            safe_name = f"photo_{int(time.time())}.jpg"
            dl_dir = Path(os.path.expanduser("~")) / "zara_uploads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            path = dl_dir / safe_name
            
            # Send status update so Owner knows it's working
            status_msg = await event.reply("⏳ **Processing image with OCR & Vision...**")
            
            await event.download_media(str(path))
            
            # Run OCR in a background thread to make it completely async / non-blocking
            from utils import ocr_image_file
            ocr_task = asyncio.to_thread(ocr_image_file, str(path))
            extracted = await ocr_task
            
            # Remove status message
            try:
                await status_msg.delete()
            except Exception:
                pass
                
            # If there's a caption, grab it
            caption = event.message.message or ""
            
            # Construct description with OCR if successful
            ocr_desc = ""
            if extracted and not extracted.startswith("Error:"):
                ocr_desc = f"\n\n[Extracted text from attached photo via OCR]:\n{extracted}"
            
            prompt_text = f"{reply_ctx}{caption}{ocr_desc}".strip()
            if not caption.strip():
                # No caption = no explicit question. Owner doesn't want a
                # two-paragraph visual breakdown of every photo — react
                # briefly like a friend and keep the image in mind as
                # context, don't narrate everything you see.
                prompt_text = (
                    f"{reply_ctx}[Owner sent a photo with no caption.{ocr_desc} "
                    f"Actually look at it and react the way a friend would who "
                    f"just glanced at it — one or two natural lines that engage "
                    f"with what's genuinely in it. Do NOT narrate or list what "
                    f"you see (he sent it, he already knows) and do NOT give a "
                    f"generic filler reaction that ignores the content. If he "
                    f"wants a full breakdown he'll ask.]"
                )
                
            import core.config as config
            # Pass both the constructed prompt text (including OCR) and the image path to Ollama Vision!
            await agent.process_message(event, prompt_text, voice_reply=config.VOICE_REPLY, image_path=str(path))
            
            # Clean up the downloaded file
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
                
        except Exception as e:
            logger.error(f"Error handling photo OCR & Vision: {e}")
            await event.reply(f"❌ Photo processing error: {e}")

    # ── @PythonHub channel posts ───────────────────────────────────────────────
    @client.on(events.NewMessage(chats=PYTHONHUB_CHANNEL))
    async def handle_pythonhub(event):
        await _channel_monitor.handle_post(event)
