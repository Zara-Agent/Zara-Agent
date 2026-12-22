"""
webhook.py — aiohttp webhook server.
Endpoints (all POST unless noted):
    /ubuntu/register    — Ubuntu daemon registers its IP
    /morning/iphone     — iPhone Shortcuts morning briefing
    /sleep              — iPhone sleep mode activated
    /wakeup             — iPhone sleep mode deactivated
    GET /ping           — health check
"""
import logging
from pathlib import Path
import threading
from datetime import datetime

import requests
from aiohttp import web

from core.config import (
    ALLOWED_CHAT_IDS, GROUP_ID, OLLAMA_URL, MODEL,
    UBUNTU_IP_FILE, WEBHOOK_PORT, WEBHOOK_SECRET, ZARA_URL,
)
from utils import send_email, strip_actions

logger = logging.getLogger(__name__)

# Shared mutable reference — set by main.py
_state = {"telethon_client": None, "ubuntu_ip": None, "gateway": None}


# ── Morning summary generator ─────────────────────────────────────────────────
async def generate_morning_summary(data: dict) -> str:
    date_str = datetime.now().strftime("%A, %d %B %Y")
    weather  = data.get("weather", "Not available")
    temp     = data.get("temp", "")
    calendar = data.get("calendar", "No events today")
    reminders = data.get("reminders", "No reminders")
    lat, lon  = data.get("lat"), data.get("lon")
    city, area = data.get("city", ""), data.get("area", "")

    location_line = ""
    if city or area:
        location_line = f"\nLocation: {', '.join(filter(None, [area, city]))}"
    elif lat and lon:
        location_line = f"\nLocation: {lat}, {lon}"

    # "Away from home" note — OPT-IN. Only fires when Owner's real home
    # coords are explicitly configured (HOME_LAT/HOME_LON in ~/.agent_env).
    # Previously these defaulted to Mumbai (19.076, 72.877) with a 5km
    # threshold, so for anyone not living in central Mumbai the briefing
    # claimed "Owner is away from home" EVERY morning → "you're travelling"
    # when he wasn't. No configured home = we don't know → say nothing.
    away_note = ""
    if lat and lon:
        import os
        home_lat = os.environ.get("HOME_LAT")
        home_lon = os.environ.get("HOME_LON")
        if home_lat and home_lon:
            try:
                dist_km = ((float(lat) - float(home_lat))**2
                           + (float(lon) - float(home_lon))**2) ** 0.5 * 111
                # 30km comfortably clears intra-city GPS jitter; only a real
                # trip out of town reads as "away".
                if dist_km > 30:
                    away_note = f"\nNote: Owner is away from home (~{dist_km:.0f}km away)."
            except (TypeError, ValueError):
                pass

    context = (
        f"Date: {date_str}\n"
        f"Weather: {weather}{(' — ' + str(temp) + '°C') if temp else ''}{location_line}\n"
        f"Calendar: {calendar}\n"
        f"Reminders: {reminders}{away_note}"
    )
    prompt_messages = [
        {
            "role": "system",
            "content": (
                "You are Owner's personal AI assistant. "
                "Generate a concise, friendly morning briefing. "
                "Include: greeting with date, weather summary, today's schedule, reminders. "
                "If location provided, mention area naturally. "
                "No markdown, plain readable text. "
                "End with a short motivational line."
            ),
        },
        {"role": "user", "content": f"Generate my morning briefing:\n\n{context}"},
    ]
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": prompt_messages,
                "stream": False,
                "options": {"temperature": 0.7, "num_ctx": 16384},
            },
            timeout=120,
        )
        summary = resp.json().get("message", {}).get("content", "").strip()
        return summary if summary else f"Good morning! {context}"
    except Exception as e:
        logger.error(f"Summary generation error: {e}")
        return f"Good morning,\n\n{context}"


# ── Route builders ────────────────────────────────────────────────────────────
def _make_router() -> web.RouteTableDef:
    router = web.RouteTableDef()

    @router.post("/ubuntu/register")
    async def ubuntu_register(request: web.Request):
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        ip       = data.get("ip")
        hostname = data.get("hostname", "unknown")
        _state["ubuntu_ip"] = ip
        logger.info(f"Ubuntu registered: {hostname} @ {ip}")
        try:
            UBUNTU_IP_FILE.write_text(ip)
        except Exception as e:
            logger.warning(f"Could not save ubuntu IP: {e}")

        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if client and owner_id and ip:
            try:
                await client.send_message(owner_id, f"🖥️ Ubuntu connected: {hostname} ({ip})")
            except Exception:
                pass
        return web.json_response({"status": "ok", "registered": ip})

    @router.post("/morning/iphone")
    async def morning_handler(request: web.Request):
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        logger.info(f"Webhook: received morning data — {list(data.keys())}")
        
        # Persist last known GPS location coordinates for PWA weather forecast
        lat = data.get("lat")
        lon = data.get("lon")
        if lat and lon:
            try:
                from core.config import DATA_DIR
                from pathlib import Path
                import json
                loc_file = Path(DATA_DIR) / "last_known_location.json"
                loc_file.write_text(json.dumps({"lat": lat, "lon": lon}))
                logger.info(f"Persisted morning GPS location coordinates: {lat}, {lon}")
            except Exception as e:
                logger.warning(f"Could not persist morning location coordinates: {e}")

        raw_summary = await generate_morning_summary(data)

        # Rephrase through agent personality
        rephrase_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a personal AI assistant for Owner. "
                    "You talk in English and feminine form. "
                    "Be conversational, warm, friendly. No asterisk actions ever."
                ),
            },
            {
                "role": "user",
                "content": f"Present this morning briefing to Owner in your own voice:\n\n{raw_summary}",
            },
        ]
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": rephrase_msgs,
                    "stream": False,
                    "options": {"temperature": 0.8, "num_ctx": 16384},
                },
                timeout=120,
            )
            final = resp.json().get("message", {}).get("content", "").strip() or raw_summary
        except Exception as e:
            logger.error(f"Rephrase error: {e}")
            err_str = str(e).lower()
            if "connection" in err_str or "refused" in err_str or "unreachable" in err_str:
                try:
                    from utils import log_ollama_downtime
                    log_ollama_downtime("WEBHOOK", f"Endpoint: /morning/iphone | Data: {list(data.keys())}")
                except Exception as le:
                    logger.error(f"Error logging downtime webhook: {le}")
            final = raw_summary

        final    = strip_actions(final)
        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None

        # Check if we have a cached morning reflection from tonight's Dreaming consolidation
        cached_reflection = ""
        try:
            from core.conversation_memory import ConversationMemory
            mem = ConversationMemory()
            cached_reflection = mem._meta_get(owner_id, "morning_reflection", "")
            if cached_reflection:
                mem._meta_set(owner_id, "morning_reflection", "") # Clear it
        except Exception as e:
            logger.error(f"Error reading cached morning reflection: {e}")

        if cached_reflection:
            final = f"{cached_reflection}\n\n📝 **Today's Schedule & Info**:\n{final}"

        # Determine target chat: use requested chat_id if specified, otherwise default to owner_id (never both)
        target_chat = data.get("chat_id") or owner_id
        if client and target_chat:
            try:
                await client.send_message(target_chat, f"🌅 Morning Briefing\n\n{final}")
            except Exception as e:
                logger.error(f"Telegram send briefing error: {e}")

        subject = f"🌅 Morning Briefing — {datetime.now().strftime('%d %b %Y')}"
        threading.Thread(target=send_email, args=(subject, final), daemon=True).start()

        # Push to iPhone via Zara
        try:
            first_line = next(
                (l.strip() for l in final.splitlines() if len(l.strip()) > 20), ""
            )
            r = requests.post(
                f"{ZARA_URL}/api/push/send",
                json={
                    "title": "🌅 Morning Brief",
                    "body":  first_line[:120] or "Your morning brief is ready.",
                    "url":   "/",
                },
                headers={"X-Secret": WEBHOOK_SECRET},
                timeout=20,
            )
            logger.info(f"Morning push: {r.status_code} {r.text}")
        except Exception as e:
            logger.error(f"Morning push error: {e}")

        return web.json_response({"status": "ok", "summary_length": len(final)})

    @router.post("/feed/ingest")
    async def feed_ingest(request: web.Request):
        """Generic n8n feed sink: {kind, items:[{id,title,url,source}]}.
        Serves the news/deals briefing sections (core/feed_digest.py)."""
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)
        try:
            from core.feed_digest import ingest
            res = ingest(data.get("kind", "misc"), data.get("items", []))
            logger.info(f"feed/ingest: {res}")
            return web.json_response(res)
        except Exception as e:
            logger.exception("feed/ingest failed")
            return web.json_response({"error": str(e)}, status=500)

    @router.post("/price/check")
    async def price_check(request: web.Request):
        """n8n Price Watch fires this every 6h (or Zara on demand):
        re-price every tracked item, push alerts on drops."""
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            import asyncio as _aio
            from core.price_watch import check_all
            res = await _aio.get_event_loop().run_in_executor(None, check_all)
            return web.json_response(res)
        except Exception as e:
            logger.exception("price/check failed")
            return web.json_response({"error": str(e)}, status=500)

    @router.post("/email/ingest")
    async def email_ingest(request: web.Request):
        """n8n Email Triage posts new-mail metadata here. Dedupe +
        classify into email_digest.db; urgent categories push instantly."""
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)
        try:
            from core.email_digest import ingest
            mails = data if isinstance(data, list) else data.get("mails", [])
            res = ingest(mails)
            logger.info(f"email/ingest: {res}")
            return web.json_response(res)
        except Exception as e:
            logger.exception("email/ingest failed")
            return web.json_response({"error": str(e)}, status=500)

    @router.post("/jobs/ingest")
    async def jobs_ingest(request: web.Request):
        """n8n Job Scan posts normalized listings here. Dedupe + score
        into jobs.db (core/job_pipeline.py). Never auto-applies."""
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)
        try:
            from core.job_pipeline import ingest
            listings = data if isinstance(data, list) else data.get("listings", [])
            # Optional source hint so a scan that returns ZERO listings is
            # still recorded. Without it a broken scraper posts nothing and
            # leaves no trace, which is the blind spot that let four healthy
            # sources look dead on 2026-08-05.
            src = data.get("source") if isinstance(data, dict) else None
            res = ingest(listings, source=src)
            logger.info(f"jobs/ingest: {res}")
            return web.json_response(res)
        except Exception as e:
            logger.exception("jobs/ingest failed")
            return web.json_response({"error": str(e)}, status=500)

    @router.post("/sleep")
    async def sleep_handler(request: web.Request):
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        
        # Save sleep trigger timestamp for Dreaming Loop
        try:
            from core.conversation_memory import ConversationMemory
            mem = ConversationMemory()
            mem._meta_set(owner_id, "last_sleep_trigger", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            mem._meta_set(owner_id, "dream_done", "0")
            logger.info("Sleep mode timestamp recorded for dreaming loop trigger.")
        except Exception as e:
            logger.error(f"Error saving sleep timestamp: {e}")

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a personal AI for Owner. Feminine, warm, friendly. No asterisk actions."},
                        {"role": "user", "content": f"Owner just turned on sleep mode at {datetime.now().strftime('%H:%M')}. Say goodnight."},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.9, "num_ctx": 16384},
                },
                timeout=30,
            )
            msg = resp.json().get("message", {}).get("content", "").strip() or "Goodnight Owner 🌙 Sleep well!"
        except Exception as e:
            err_str = str(e).lower()
            if "connection" in err_str or "refused" in err_str or "unreachable" in err_str:
                try:
                    from utils import log_ollama_downtime
                    log_ollama_downtime("WEBHOOK", f"Endpoint: /sleep | Details: Sleep mode activated")
                except Exception as le:
                    logger.error(f"Error logging downtime webhook: {le}")
            msg = "Goodnight Owner 🌙 Sleep well!"
        msg = strip_actions(msg)
        try:
            data = await request.json()
        except Exception:
            data = {}
        target_chat = data.get("chat_id") or owner_id
        if client and target_chat:
            try:
                await client.send_message(target_chat, msg)
            except Exception:
                pass
        try:
            r = requests.post(
                f"{ZARA_URL}/api/push/send",
                json={"title": "🌙 Goodnight", "body": msg[:120], "url": "/"},
                headers={"X-Secret": WEBHOOK_SECRET},
                timeout=10,
            )
            logger.info(f"Sleep push: {r.status_code} {r.text}")
        except Exception as e:
            logger.error(f"Sleep push error: {e}")
        return web.json_response({"status": "ok"})

    @router.post("/wakeup")
    async def wakeup_handler(request: web.Request):
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a personal AI for Owner. Feminine, warm, friendly. No asterisk actions."},
                        {"role": "user", "content": f"Owner just woke up at {datetime.now().strftime('%H:%M')}. Say good morning."},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.9, "num_ctx": 16384},
                },
                timeout=30,
            )
            msg = resp.json().get("message", {}).get("content", "").strip() or "Good morning Owner ☀️ Hope you slept well!"
        except Exception as e:
            err_str = str(e).lower()
            if "connection" in err_str or "refused" in err_str or "unreachable" in err_str:
                try:
                    from utils import log_ollama_downtime
                    log_ollama_downtime("WEBHOOK", f"Endpoint: /wakeup | Details: Wakeup trigger received")
                except Exception as le:
                    logger.error(f"Error logging downtime webhook: {le}")
            msg = "Good morning Owner ☀️ Hope you slept well!"
        msg = strip_actions(msg)
        try:
            data = await request.json()
        except Exception:
            data = {}
        target_chat = data.get("chat_id") or owner_id
        if client and target_chat:
            try:
                await client.send_message(target_chat, msg)
            except Exception:
                pass
        try:
            r = requests.post(
                f"{ZARA_URL}/api/push/send",
                json={"title": "☀️ Good Morning", "body": msg[:120], "url": "/"},
                headers={"X-Secret": WEBHOOK_SECRET},
                timeout=10,
            )
            logger.info(f"Wakeup push: {r.status_code} {r.text}")
        except Exception as e:
            logger.error(f"Wakeup push error: {e}")
        return web.json_response({"status": "ok"})

    @router.post("/github/webhook")
    async def github_webhook(request: web.Request):
        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        
        try:
            event_type = request.headers.get("X-GitHub-Event", "ping")
            data = await request.json()
        except Exception as e:
            logger.error(f"GitHub webhook parse error: {e}")
            return web.json_response({"error": "invalid json"}, status=400)
            
        logger.info(f"GitHub webhook triggered: {event_type}")
        
        if event_type == "ping":
            msg = "📡 **GitHub Webhook Configured successfully!**"
            
        elif event_type == "watch":
            action = data.get("action", "starred")
            repo = data.get("repository", {}).get("full_name", "Unknown Repo")
            sender = data.get("sender", {}).get("login", "someone")
            msg = f"⭐ **GitHub Star Alert!**\nUser `@{sender}` {action} your repository **{repo}**!"
            
        elif event_type == "fork":
            repo = data.get("repository", {}).get("full_name", "Unknown Repo")
            forkee = data.get("forkee", {}).get("full_name", "Unknown Fork")
            sender = data.get("sender", {}).get("login", "someone")
            msg = f"🍴 **GitHub Fork Alert!**\nUser `@{sender}` forked **{repo}** into **{forkee}**!"
            
        elif event_type == "push":
            ref = data.get("ref", "")
            branch = ref.split("/")[-1] if ref else "unknown"
            repo = data.get("repository", {}).get("full_name", "Unknown Repo")
            sender = data.get("sender", {}).get("login", "someone")
            commits = data.get("commits", [])
            
            commit_lines = []
            for c in commits[:3]:
                msg_short = c.get("message", "").split("\n")[0]
                commit_lines.append(f"• `{c.get('id', '')[:7]}`: *{msg_short}*")
                
            commit_text = "\n".join(commit_lines)
            msg = f"🚀 **GitHub Push Alert!**\nUser `@{sender}` pushed to **{repo}** (branch: `{branch}`):\n\n{commit_text}"
            
        else:
            repo = data.get("repository", {}).get("full_name", "Unknown Repo")
            sender = data.get("sender", {}).get("login", "someone")
            msg = f"📡 **GitHub Event: {event_type}**\nRepository: **{repo}**\nTriggered by: `@{sender}`"

        if client and owner_id and msg:
            try:
                await client.send_message(owner_id, msg)
            except Exception as e:
                logger.error(f"Failed to forward GitHub webhook alert: {e}")
                
        return web.json_response({"status": "ok"})

    @router.post("/deliver/file")
    async def deliver_file(request: web.Request):
        """Deliver a local file to Owner's Telegram via the live Telethon
        client.  Used by the Discord process (agents work on Discord, files
        land on Telegram where Owner can actually open them).  Same-host
        only: the path is read straight off the shared filesystem.
        Body: {"path": "<abs or repo-rel path>", "caption": "<optional>"}."""
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        path = (data.get("path") or "").strip()
        caption = (data.get("caption") or "").strip()[:1024]
        if not path:
            return web.json_response({"error": "path required"}, status=400)

        # Resolve repo-relative paths against the bot's cwd (~/files).
        import os
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        if not os.path.exists(path):
            return web.json_response(
                {"error": f"file not found: {path}"}, status=404)

        client   = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not client or not owner_id:
            return web.json_response(
                {"error": "telegram client unavailable"}, status=503)
        try:
            await client.send_file(owner_id, path,
                                   caption=caption or None)
        except Exception as e:
            logger.exception("deliver/file send failed")
            return web.json_response({"error": str(e)}, status=500)
        logger.info(f"Webhook: delivered file to Telegram — {os.path.basename(path)}")
        return web.json_response({"ok": True, "delivered": os.path.basename(path)})

    @router.post("/deliver/message")
    async def deliver_message(request: web.Request):
        """Send a text message to Owner's Telegram via the LIVE Telethon client.

        The file sibling above already existed; this is the text case. It runs
        on the live client on purpose — opening a second TelegramClient on the
        same StringSession to send one message risks invalidating the session
        the whole bot is running on.

        Body: {"text": "...", "parse_mode": "md"|"html"|null}.
        """
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        text = (data.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "text required"}, status=400)
        mode = data.get("parse_mode")
        if mode not in (None, "md", "markdown", "html"):
            return web.json_response({"error": f"bad parse_mode: {mode}"}, status=400)

        client = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not client or not owner_id:
            return web.json_response(
                {"error": "telegram client unavailable"}, status=503)
        try:
            await client.send_message(owner_id, text, parse_mode=mode)
        except Exception as e:
            logger.exception("deliver/message send failed")
            return web.json_response({"error": str(e)}, status=500)
        logger.info(f"Webhook: delivered message to Telegram ({len(text)} chars, "
                    f"parse_mode={mode})")
        return web.json_response({"ok": True, "chars": len(text)})

    @router.post("/agent/run")
    async def agent_run(request: web.Request):
        """Run one sub-agent inside the live process and return its output.

        Body: {"agent": "recruiter", "task": "...", "deliver": false}
        `deliver` also sends the result to Owner on Telegram.

        Sub-agents need `context["gateway"]` for their tool registry, and that
        object only exists here — this is the only way to run one without
        standing up a second Gateway alongside the live one.
        """
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        agent = (data.get("agent") or "").strip().lower()
        task = (data.get("task") or "").strip()
        if not agent or not task:
            return web.json_response(
                {"error": "agent and task are required"}, status=400)

        gw = _state.get("gateway")
        if gw is None:
            return web.json_response({"error": "gateway unavailable"}, status=503)

        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        try:
            from agents.subagent_base import SubAgentRunner
            res = await SubAgentRunner.run(
                agent, task,
                context={"gateway": gw, "session": None},
                chat_id=owner_id)
        except Exception as e:
            logger.exception("agent/run failed")
            return web.json_response({"error": str(e)}, status=500)

        out = getattr(res, "output", "") or ""
        status = getattr(res, "status", "unknown")
        if data.get("deliver") and owner_id and _state.get("telethon_client"):
            # Deliver the FILES too, with a link that renders them. This
            # endpoint only ever sent the text, so an agent that built a page
            # described it and handed over nothing — the same shape as the
            # CBZ that was never sent.
            _links = []
            for _fp in (getattr(res, "files", None) or []):
                try:
                    from core import filelinks
                    _p = filelinks.preview(_fp)
                    if _p:
                        _links.append(f"▶️ open: {_p}")
                    _d = filelinks.share(_fp)
                    if _d:
                        _links.append(f"📎 {Path(_fp).name} — {_d}")
                except Exception as _le:  # noqa: BLE001
                    logger.warning("agent/run: no link for %s: %s", _fp, _le)
            _body = f"**{agent}**\n\n{out}"
            if _links:
                _body += "\n\n" + "\n".join(_links)
            try:
                await _state["telethon_client"].send_message(
                    owner_id, _body[:4000])
            except Exception:
                logger.warning("agent/run: could not deliver to telegram")
        logger.info("Webhook: agent/run %s -> %s (%d chars)",
                    agent, status, len(out))
        # `branch` lets a caller VERIFY rather than believe. A worktree agent's
        # edits never touch the main working tree and the worktree itself is
        # dropped when the run ends, so `git show <branch>:<path>` is the only
        # ground truth available afterwards. coder_eval read the main tree and
        # therefore scored every run as "not fixed" no matter what happened.
        return web.json_response({"ok": status != "error", "agent": agent,
                                  "status": status, "output": out,
                                  "branch": getattr(res, "branch", None),
                                  "files": list(getattr(res, "files", None)
                                                or [])})

    @router.post("/resume/tailor")
    async def resume_tailor(request: web.Request):
        """Tailor Owner's resume to one job and send him the PDF on Telegram.

        Called by the n8n "Resume Tailor" workflow — n8n owns the flow (Telegram
        link in, Job Scan matches, fetching the posting), but it can't run
        tectonic or the telethon client, so the compile + delivery live here.

        Body: {"job_url": "...", | "jd_text": "...",
               "title": "optional label", "deliver": true}
        Never applies to anything; it produces a PDF for Owner to send himself.
        """
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        job_url = (data.get("job_url") or "").strip()
        jd_text = (data.get("jd_text") or "").strip()
        title = (data.get("title") or "").strip()
        deliver = data.get("deliver", True)
        if not job_url and not jd_text:
            return web.json_response(
                {"error": "job_url or jd_text required"}, status=400)

        # Fetching, the LLM call and 1-3 LaTeX passes are all blocking and can
        # take ~20s — keep them off the webhook's event loop.
        import asyncio
        loop = asyncio.get_event_loop()
        try:
            from core.resume_tailor import tailor_and_build
            res = await loop.run_in_executor(
                None, lambda: tailor_and_build(jd_text=jd_text, job_url=job_url,
                                              title=title))
        except Exception as e:
            logger.exception("resume/tailor failed")
            return web.json_response({"error": str(e)}, status=500)

        out = {"ok": True, "pdf": res["pdf"], "notes": res["notes"],
               "tailored": res["tailored"], "delivered": False}
        if not deliver:
            return web.json_response(out)

        client = _state["telethon_client"]
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not client or not owner_id:
            out["error"] = "telegram client unavailable"
            return web.json_response(out, status=503)
        head = f"\U0001F4C4 Resume tailored for {title or 'this role'}"
        if job_url:
            head += f"\n{job_url}"
        if res["notes"]:
            head += f"\n\n{res['notes']}"
        head += "\n\n(you apply \u2014 I never send applications)"
        try:
            await client.send_file(owner_id, res["pdf"],
                                   caption=head[:1024])
            out["delivered"] = True
        except Exception as e:
            logger.exception("resume/tailor delivery failed")
            out["error"] = str(e)
            return web.json_response(out, status=500)
        logger.info("Webhook: delivered tailored resume (%s)", title or job_url)
        return web.json_response(out)

    @router.post("/resume/update")
    async def resume_update(request: web.Request):
        """Apply a free-text edit to Owner's resume and send the rebuilt PDF.

        The sibling of /resume/tailor: tailor re-angles the resume for ONE job
        and leaves resume.json alone, while this one actually CHANGES the
        stored resume ("change Present to July 2026", "add Hindi to skills").

        Called by the n8n `resume-update` workflow, which the always-on
        update_latex_resume skill fires. That workflow did not exist until
        2026-08-06 -- the skill had always failed with
        `no workflow named 'resume-update'`, so every "change X in my resume"
        request silently fell through to the wrong tool.

        Body: {"instruction": "...", "dry_run": false, "deliver": true}
        """
        if request.headers.get("X-Secret", "") != WEBHOOK_SECRET:
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        instruction = (data.get("instruction") or data.get("user_message")
                       or data.get("message") or "").strip()
        if not instruction:
            return web.json_response(
                {"error": "instruction required"}, status=400)
        dry_run = bool(data.get("dry_run", False))
        deliver = data.get("deliver", True)

        # An LLM call plus 1-3 tectonic passes: blocking, ~20s. Same treatment
        # as /resume/tailor -- keep it off the webhook's event loop.
        import asyncio
        loop = asyncio.get_event_loop()
        try:
            from core.resume_edit import edit_resume
            res = await loop.run_in_executor(
                None, lambda: edit_resume(instruction, dry_run=dry_run))
        except Exception as e:
            logger.exception("resume/update failed")
            return web.json_response({"error": str(e)}, status=500)

        if not res.get("ok"):
            # A refusal is a normal outcome here (ambiguous instruction, no
            # matching entry). 200 with ok=false, so the caller can show the
            # reason instead of an opaque "Error in workflow".
            logger.info("Webhook: resume/update declined — %s", res.get("error"))
            return web.json_response({"ok": False, "error": res.get("error")})

        out = {"ok": True, "changes": res.get("changes", []),
               "pdf": res.get("pdf"), "delivered": False}
        if dry_run or not deliver:
            return web.json_response(out)

        client = _state.get("telethon_client")
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not client or not owner_id:
            out["error"] = "telegram client unavailable"
            return web.json_response(out, status=503)
        head = "\U0001F4C4 Resume updated\n\n" + "\n".join(
            f"• {c}" for c in res.get("changes", []))
        try:
            await client.send_file(owner_id, res["pdf"], caption=head[:1024])
            out["delivered"] = True
        except Exception as e:
            logger.exception("resume/update delivery failed")
            out["error"] = str(e)
            return web.json_response(out, status=500)
        logger.info("Webhook: delivered updated resume (%s)",
                    "; ".join(res.get("changes", []))[:160])
        return web.json_response(out)

    @router.get("/a/{token}")
    @router.get("/p/{token}")
    async def artifact_preview(request: web.Request):
        """Render an artifact by token, INLINE.

        No X-Secret here on purpose: a tapped link cannot send a header, so
        the unguessable token IS the secret — the same model /dl/ has always
        used. filelinks.resolve validates it, enforces the expiry, and
        refuses sensitive paths, and only the deliberate type allowlist is
        served inline (everything else falls back to a download rather than
        being executed by the browser).
        """
        try:
            from core import filelinks
            path = filelinks.resolve(request.match_info.get("token", ""))
        except Exception as e:  # noqa: BLE001
            return web.Response(text=f"preview error: {e}", status=500)
        if path is None:
            return web.Response(text="link expired or not found", status=404)
        ctype = None
        try:
            from core import filelinks as _fl
            ctype = _fl.content_type_for(path)
        except Exception:  # noqa: BLE001
            ctype = None
        if not ctype:
            return web.FileResponse(path, headers={
                "Content-Disposition": f'attachment; filename="{path.name}"'})
        return web.FileResponse(path, headers={
            "Content-Type": ctype,
            "Content-Disposition": f'inline; filename="{path.name}"',
            "Cache-Control": "no-store",
            "X-Frame-Options": "SAMEORIGIN",
        })

    @router.get("/dl/{token}")
    async def artifact_download(request: web.Request):
        """Same token store, forced as a download."""
        try:
            from core import filelinks
            path = filelinks.resolve(request.match_info.get("token", ""))
        except Exception as e:  # noqa: BLE001
            return web.Response(text=f"download error: {e}", status=500)
        if path is None:
            return web.Response(text="link expired or not found", status=404)
        return web.FileResponse(path, headers={
            "Content-Disposition": f'attachment; filename="{path.name}"'})

    @router.get("/ping")
    async def ping(request: web.Request):
        return web.json_response({"status": "alive", "time": datetime.now().isoformat()})

    return router


async def start_webhook(state: dict):
    """Start the aiohttp server. Pass in the shared state dict from main.py."""
    _state.update(state)
    app = web.Application()
    app.add_routes(_make_router())
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", WEBHOOK_PORT)
    await site.start()
    logger.info(f"Webhook server started on port {WEBHOOK_PORT}")
    print(f"🌐 Webhook listening on 0.0.0.0:{WEBHOOK_PORT}")
