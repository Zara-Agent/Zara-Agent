"""Routes: sub-agents, tools, logs, sandbox and chat."""

import asyncio
from zara_server_app.config import DATA_DIR, WEBHOOK_SECRET
from pathlib import Path
from zara_server_app.gateway import _ensure_gateway
from zara_server_app.auth import _get_session
from aiohttp import web


# ── API: subagents ────────────────────────────────────────────────────────────

async def api_agents_active(request: web.Request) -> web.Response:
    """Who is working right now, and what finished lately.

    Read from core.agent_status, NOT from this process's Gateway: the bot
    (zara-telegram) runs the sub-agents in a different process, so
    Gateway._agent_inflight here is always empty. The status file is the only
    thing that actually knows.
    """
    if not _get_session(request) and request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        from core import agent_status
        return web.json_response(agent_status.snapshot())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_subagents(request: web.Request) -> web.Response:
    try:
        import agents.subagent_base as subagent_base
        return web.json_response(subagent_base.list_agents())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_run_subagent(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        agent_name = data.get("agent")
        task = data.get("task")
        if not agent_name or not task:
            return web.json_response({"error": "missing agent or task"}, status=400)
        import agents.subagent_base as subagent_base
        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        result = await subagent_base.SubAgentRunner.run(agent_name, task, {}, chat_id=chat_id)
        return web.json_response(result.to_dict())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: tools ────────────────────────────────────────────────────────────────

async def api_tools(request: web.Request) -> web.Response:
    try:
        gw = await _ensure_gateway()
        tool_list = []
        for s in gw.registry.all():
            tool_list.append({
                "name": s.name,
                "description": s.description,
                # Skill.parameters, not .schema — the field has always been
                # called parameters (gateway/skill.py:68). s.schema raised
                # AttributeError and killed the whole Tools tab with
                # "Failed to load tools: 'Skill' object has no attribute
                # 'schema'" (seen 2026-08-05).
                "parameters": (getattr(s, "parameters", None) or {}).get("properties", {}),
                "category": getattr(s, "category", "general"),
                "always_on": bool(getattr(s, "always_on", False)),
            })
        return web.json_response(tool_list)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: logs ─────────────────────────────────────────────────────────────────

async def api_logs(request: web.Request) -> web.Response:
    try:
        log_path = Path(DATA_DIR) / "agent_v2.log"
        if not log_path.exists():
            log_path = Path(DATA_DIR) / "agent.log"
        downtime_path = Path(DATA_DIR) / "ollama_downtime.log"
        
        agent_lines = []
        if log_path.exists():
            agent_lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            
        downtime_lines = []
        if downtime_path.exists():
            downtime_lines = downtime_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            
        combined_logs = []
        if downtime_lines:
            # Filter empty lines
            downtime_lines = [l for l in downtime_lines if l.strip()]
            if downtime_lines:
                combined_logs.append("⚠️ --- OLLAMA RECOVERY DOWNTIME LOGS --- ⚠️")
                combined_logs.extend(downtime_lines[-30:])
                combined_logs.append("\n⚙️ --- ACTIVE DIAGNOSTICS (AGENT LOGS) --- ⚙️")
        
        combined_logs.extend(agent_lines[-50:])
        
        if not combined_logs:
            return web.json_response({"logs": "No active logs found."})
            
        return web.json_response({"logs": "\n".join(combined_logs)})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: sandbox ──────────────────────────────────────────────────────────────

async def api_run_sandbox(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        code = data.get("code")
        if not code:
            return web.json_response({"error": "missing code"}, status=400)
        from agents.filesystem_agent import run_python_sandbox
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, run_python_sandbox, code, 30)
        return web.json_response(result)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ── API: Chat ─────────────────────────────────────────────────────────────────
# Sub-agents the PWA chat can address directly (pet name + canonical name).
_PWA_AGENTS = {
    "rhea": "coder", "sia": "reasoner", "myra": "recruiter",
    "zoya": "researcher", "nova": "ml_intern",
    "coder": "coder", "reasoner": "reasoner", "recruiter": "recruiter",
    "researcher": "researcher", "ml_intern": "ml_intern",
}


async def api_chat_send(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        message = (data.get("message") or "").strip()
        agent = (data.get("agent") or "").strip().lower()
        # A leading @mention overrides the dropdown: "@rhea fix the bug".
        if message.startswith("@"):
            head, _, rest = message[1:].partition(" ")
            if head.lower() in _PWA_AGENTS:
                agent = head.lower()
                message = rest.strip()
        if not message:
            return web.json_response({"error": "missing message"}, status=400)

        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        gw = await _ensure_gateway()
        import re

        # Direct sub-agent call: run it SYNCHRONOUSLY (the PWA is request/
        # response, and Telegram async delivery may be down). Return its
        # output inline + download links for any files it produced.
        if agent in _PWA_AGENTS:
            import agents.subagent_base as sab
            canonical = _PWA_AGENTS[agent]
            result = await sab.SubAgentRunner.run(
                canonical, message, {"gateway": gw}, None)
            reply = result.output or "(no output)"
            for fpath in (getattr(result, "files", None) or []):
                try:
                    from core import filelinks
                    from pathlib import Path as _P
                    url = filelinks.share(fpath)
                    if url:
                        reply += f"\n\n📎 {_P(fpath).name} — {url}"
                except Exception:
                    pass
            return web.json_response({"status": "ok", "reply": reply, "agent": canonical})

        result = await gw.handle_user_message(chat_id, message)
        reply = result.assistant_text or ""
        # Strip TONE bracket tags for clean PWA chat display
        reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", reply, flags=re.IGNORECASE)
        return web.json_response({"status": "ok", "reply": reply, "agent": "zara"})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def api_chat_history(request: web.Request) -> web.Response:
    try:
        import re
        from memory_layer.store import Store as _MdStore
        from core.config import ALLOWED_CHAT_IDS
        chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        store = _MdStore()
        # Build a simple recent-history list from the markdown store.
        # We query the last 30 days and take the most recent turns.
        from datetime import datetime, timedelta
        days = []
        for i in range(30):
            day = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            days.append(day)
        raw_turns = []
        for day in days:
            try:
                raw_turns.extend(store.load_day(day))
            except Exception:
                pass
        # raw_turns is list of {"ts_iso": ..., "role": ..., "content": ...}
        raw_turns.sort(key=lambda t: t.get("ts_iso", ""), reverse=True)
        history = raw_turns[:30]
        cleaned_history = []
        for m in history:
            role = m.get("role", "")
            content = m.get("content", "")
            ts = m.get("ts_iso", "")[:19]  # YYYY-MM-DDTHH:MM:SS
            ts = ts.replace("T", " ")
            # Strip TONE bracket tags for clean PWA chat display
            content = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", content, flags=re.IGNORECASE)
            cleaned_history.append({"role": role, "content": content, "ts": ts})
        # Reverse so oldest first
        cleaned_history.reverse()
        return web.json_response(cleaned_history)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)
