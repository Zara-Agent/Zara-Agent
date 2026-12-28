"""
android_agent.py — AndroidAgent: defines all tools, executes them (with evolution
           fallback), and processes incoming Telegram messages end-to-end.

INTEGRATION NOTES (telegram_tools + tool_engine):
  _TG_REGISTRY is a module-level dict populated by main_v2.py before handlers
  start. It holds all Telegram-user-account tools AND the tool-engine tools.
  _native_execute checks _TG_REGISTRY automatically for any unknown name,
  so new tools created at runtime are immediately callable without restart.
"""
import asyncio
import json
import logging
import os
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import requests

from ollama_auth import signout as _ollama_signout, \
    signin_capture_url as _ollama_signin_capture_url  # 2026-08-08 non-blocking re-auth

import proactive as _proactive_mod
import utils.stickers as _stickers_mod
from core.config import (
    chat_user_name,
    ALLOWED_CHAT_IDS, DATA_DIR, GROUP_ID, MAX_MESSAGE_LENGTH,
    MAX_OUTPUT_LENGTH, MODEL, NOTION_BASE, NOTION_TOKEN, NOTION_VERSION,
    OLLAMA_URL, SCREENSHOT_DIR, TELEGRAM_TOKEN, UBUNTU_PORT, UBUNTU_SECRET,
    WEBHOOK_SECRET, ZARA_URL,
)
from core.tool_evolver import GeneticEvolver
from core.hindsight import HindsightMemory

# 2026-07-24: Evolver Engine has been auto-mutating telegram / file / Discord
# tools whenever they error, producing "ImportError: __import__ not found"
# in the sandbox and spamming users with "🧬 Evolver Engine Activated" DMs
# for tools it has no business touching.  Gate auto-mutation behind an
# explicit allowlist.  Empty by default = effectively disabled.  To re-enable
# for a specific tool, add its name to the set below.
EVOLVER_ALLOWED_TOOLS: set = set()
from core.conversation_memory import ConversationMemory
from core.security import is_path_safe, sanitize_command
from core.system_prompt import build_system_prompt
from utils import TimerManager, strip_actions, VoiceHandler
from utils.web_utils import web_fetch, web_search

logger         = logging.getLogger(__name__)
_hindsight     = HindsightMemory()
_sticker_cache = _stickers_mod.StickerCache()

# ── Headroom ZCC Reversible Context Compression Cache ─────────────────────────
_headroom_cache = {}

def zcc_compress(messages: List[Dict], threshold: int = 1500) -> List[Dict]:
    """
    Intelligent, reversible CCR Context Compressor (ZCC).
    Applies content-aware compression to long tool logs, JSON arrays, and prose
    exceeding the threshold, replacing them with a marker and caching the originals.
    """
    import hashlib
    optimized = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        
        # We only compress tool results or user assistant history that is very long
        if role in ("tool", "assistant", "user") and len(content) > threshold:
            # Generate hash key for retrieval
            hash_val = hashlib.md5(content.encode("utf-8")).hexdigest()[:8]
            _headroom_cache[hash_val] = content
            
            # Smart content-aware summary
            preview = ""
            if content.startswith("[") or content.startswith("{"):
                # JSON/Array content
                preview = content[:200] + " ... [JSON Data]"
            elif "def " in content or "import " in content:
                # Code content
                preview = content[:200] + " ... [Python Code]"
            else:
                preview = content[:200] + " ... [Text]"
                
            compressed_content = (
                f"{preview}\n\n"
                f"[ZCC CCR Marker: Original context compressed to save tokens. "
                f"You can recover this entire data losslessly at any time by calling "
                f"the 'headroom_retrieve' tool with hash='{hash_val}']"
            )
            
            new_msg = msg.copy()
            new_msg["content"] = compressed_content
            optimized.append(new_msg)
        else:
            optimized.append(msg)
            
    return optimized

# Set by main_v2.py
telethon_client = None
_ubuntu_ip: Optional[str] = None
_waiting_for_bruno: bool  = False

# ── Telegram-tools / tool-engine registry ─────────────────────────────────────
# Populated by main_v2.py via register_telegram_tools() + register_tool_engine()
# before register_handlers() creates AndroidAgent().
# Shape: { tool_name: {"fn": async_fn(params)->dict, "description": str} }
_TG_REGISTRY: Dict = {}

# Tools whose success means new entries were added to _TG_REGISTRY and the
# Ollama schema list must be refreshed.
_SCHEMA_REFRESH_TOOLS = {"design_tool", "batch_design_tools", "fix_tool",
                          "register_raw_tool", "delete_tool"}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for the tg-registry bridge
# ─────────────────────────────────────────────────────────────────────────────

def _dict_to_str(result: dict) -> str:
    """Convert a _TG_REGISTRY tool result dict to a human-readable string."""
    if not isinstance(result, dict):
        return str(result)
    if result.get("status") == "error":
        return f"❌ {result.get('message', 'Unknown error')}"
    msg  = result.get("message", "Done")
    data = result.get("data")
    if data is None:
        return f"✅ {msg}"
    if isinstance(data, (dict, list)):
        dumped = json.dumps(data, indent=2, default=str)
        if len(dumped) > 2500:
            dumped = dumped[:2500] + "\n…"
        return f"✅ {msg}\n```json\n{dumped}\n```"
    return f"✅ {msg}\n{data}"


def _tg_tool_schema(name: str, desc: str) -> dict:
    """
    Parse a telegram_tools docstring into an Ollama-compatible tool schema.
    Docstring format (as written in telegram_tools.py):
      First lines = plain-English description.
      'params: key (type), key2? (type), ...' line = param spec.
      '?' suffix means optional. Type hints: int/integer, bool, list, float → schema types.
    """
    lines      = desc.strip().splitlines()
    desc_lines = []
    param_str  = None

    for line in lines:
        s = line.strip()
        if s.lower().startswith("params:"):
            param_str = s[7:].strip()
        else:
            desc_lines.append(s)

    clean_desc = " ".join(desc_lines).strip() or desc[:200]

    properties: Dict[str, dict] = {}
    required:   List[str]       = []

    if param_str:
        # Split on ", " that is followed by a word char (avoids splitting inside type hints)
        parts = re.split(r",\s*(?=[A-Za-z_])", param_str)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            # optional if '?' before first '(' or end-of-name
            name_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\?)?", part)
            if not name_match:
                continue
            pname    = name_match.group(1)
            optional = name_match.group(2) == "?" or "?" in part.split("(")[0]

            # type from parens
            type_match = re.search(r"\(([^)]+)\)", part)
            hint       = (type_match.group(1) if type_match else "").lower()

            if "int" in hint or "epoch" in hint:
                jtype = "integer"
            elif "bool" in hint:
                jtype = "boolean"
            elif "list" in hint or "[]" in hint:
                jtype = "array"
            elif "float" in hint or "number" in hint:
                jtype = "number"
            else:
                jtype = "string"

            # inline description = text after ' — ' or '- '
            idesc_match = re.search(r"[—\-]\s*(.+)$", part)
            prop: dict  = {"type": jtype}
            if idesc_match:
                prop["description"] = idesc_match.group(1).strip()

            properties[pname] = prop
            if not optional:
                required.append(pname)

    return {
        "type": "function",
        "function": {
            "name":        name,
            "description": clean_desc,
            "parameters": {
                "type":       "object",
                "properties": properties,
                "required":   required,
            },
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# AndroidAgent
# ─────────────────────────────────────────────────────────────────────────────

class AndroidAgent:
    def __init__(self, *, memory_store: Optional["Store"] = None):
        self.memory  = ConversationMemory()
        self.evolver = GeneticEvolver()
        self.load_dynamic_skills()
        self.tools   = self._define_tools()   # includes _TG_REGISTRY entries
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        # Suppress telethon.client.users warnings about GetUsersRequest
        logging.getLogger('telethon.client.users').setLevel(logging.ERROR)
        # Phase 13: v1 path writes to the markdown store fire-and-forget.
        # The v2 path (gateway) uses its own WriteGate (per-chat PII
        # approval) — see memory_layer.write_gate.  v1 silently drops
        # dirty turns (a debug log notes the drop) to keep the wiring
        # in the v1 handlers simple.
        self.memory_store = memory_store

    # ---- markdown memory writes (Phase 13) --------------------------------

    def _enqueue_memory_write(
        self,
        chat_id: int,
        role: str,
        content: str,
        *,
        ts_iso: Optional[str] = None,
    ) -> None:
        """Fire-and-forget write to the markdown memory store.

        Mirrors `ConversationMemory.add` semantics:
          - no-op if no store is attached (memory_store=None)
          - PII pre-check: drop dirty turns silently (v1 path)
          - spawn a daemon thread that calls store.append_turn

        The bg thread catches all exceptions and logs them — the
        agent loop is never blocked by a markdown write.
        """
        if self.memory_store is None:
            return
        if not content:
            return
        # PII pre-check (v1 path is more conservative than v2:
        # v2 asks the user y/n; v1 just drops).
        try:
            from memory_layer.pii import scan as _pii_scan
            sr = _pii_scan(content)
            if not sr.clean:
                logger.debug(
                    f"v1 dropped PII turn (chat={chat_id}, role={role}, "
                    f"spans={len(sr.spans)})"
                )
                return
        except Exception as e:
            logger.exception(f"v1 PII pre-check failed: {e}")
            # fall through and write anyway — the bg thread can also fail
        # generate a synchronous ISO ts if not provided
        if ts_iso is None:
            ts_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        # strip the v1 `current_ts` "YYYY-MM-DD HH:MM:SS" → "YYYY-MM-DDTHH:MM:SS"
        ts_iso = ts_iso.replace(" ", "T")[:19]
        try:
            threading.Thread(
                target=self._write_turn_bg,
                args=(chat_id, role, content, ts_iso),
                daemon=True,
            ).start()
        except Exception as e:
            logger.exception(f"v1 _enqueue_memory_write spawn failed: {e}")

    def _write_turn_bg(
        self,
        chat_id: int,
        role: str,
        content: str,
        ts_iso: str,
    ) -> None:
        """The bg-thread body.  Catches all exceptions; never raises."""
        try:
            day = ts_iso[:10]
            self.memory_store.append_turn(day, ts_iso, role, content)
        except Exception as e:
            logger.exception(
                f"v1 markdown write failed (chat={chat_id}, role={role}): {e}"
            )

    def load_dynamic_skills(self):
        """Loads dynamically crystallized skills from the skills directory into _TG_REGISTRY."""
        import os
        import importlib.util
        skills_dir = os.path.expanduser("~/zara_memory/skills")
        if not os.path.exists(skills_dir):
            os.makedirs(skills_dir, exist_ok=True)
            return

        for fname in os.listdir(skills_dir):
            if fname.endswith(".py"):
                name = fname[:-3]
                fpath = os.path.join(skills_dir, fname)
                try:
                    spec = importlib.util.spec_from_file_location(name, fpath)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    
                    if hasattr(module, "execute") and module.__doc__:
                        _TG_REGISTRY[name] = {
                            "fn": lambda params, m=module: m.execute(params, telethon_client),
                            "description": module.__doc__.strip()
                        }
                        logger.info(f"Loaded dynamic skill tool: {name}")
                except Exception as e:
                    logger.error(f"Failed to load dynamic skill {name}: {e}")

    # ── tool definitions ──────────────────────────────────────────────────────
    def _define_tools(self) -> List[Dict]:
        def fn(name, desc, props, required=None):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required or [],
                    },
                },
            }

        native = [
            fn("set_timer",         "Set countdown timer in minutes (1-1440)",
               {"minutes": {"type": "integer"}, "message": {"type": "string"}},
               ["minutes"]),
            fn("execute_shell",     "Execute a shell command",
               {"command": {"type": "string"}, "timeout": {"type": "integer", "default": 30}},
               ["command"]),
            fn("create_file",       "Create file (use /sdcard/ or ~/ paths)",
               {"path": {"type": "string"}, "content": {"type": "string"}},
               ["path", "content"]),
            fn("read_file",         "Read file content",
               {"path": {"type": "string"}, "limit": {"type": "integer", "default": 5000}},
               ["path"]),
            fn("list_directory",    "List directory contents",
               {"path": {"type": "string", "default": "."}}),
            fn("get_device_info",   "Get battery, storage, memory info", {}),
            fn("take_screenshot",   "Take screenshot",
               {"filename": {"type": "string", "default": "screenshot.png"}}),
            fn("open_app",          "Launch Android app",
               {"package": {"type": "string"}}, ["package"]),
            fn("send_sms",          "Send SMS",
               {"number": {"type": "string"}, "message": {"type": "string"}},
               ["number", "message"]),
            fn("input_text",        "Type text into focused field",
               {"text": {"type": "string"}}, ["text"]),
            fn("copy_to_clipboard", "Copy text to clipboard",
               {"text": {"type": "string"}}, ["text"]),
            fn("scrape_web",        "Scrape a URL and save to file",
               {"url": {"type": "string"}, "selector": {"type": "string"}},
               ["url"]),
            fn("web_search",        "Search the web via DuckDuckGo",
               {"query": {"type": "string"}, "num_results": {"type": "integer", "default": 5}},
               ["query"]),
            fn("web_fetch",         "Fetch and read a URL",
               {"url": {"type": "string"}, "query": {"type": "string"}},
               ["url"]),
            fn("send_document",     "Send a file from device to chat",
               {"path": {"type": "string"}, "caption": {"type": "string"}},
               ["path"]),
            fn("react_to_message",  "React with an emoji",
               {"emoji": {"type": "string"}}, ["emoji"]),
            fn("reply_to_message",  "Quoted reply to user message",
               {"text": {"type": "string"}}, ["text"]),
            fn("send_sticker",      "Send a sticker (category: normal)",
               {"category": {"type": "string", "enum": ["normal"]}},
               ["category"]),
            fn("ubuntu_shell",      "Run shell command on Owner's Ubuntu laptop",
               {"cmd": {"type": "string"}, "timeout": {"type": "integer"}},
               ["cmd"]),
            fn("ubuntu_open",       "Open an app on Ubuntu",
               {"app": {"type": "string"}}, ["app"]),
            fn("ubuntu_notify",     "Desktop notification on Ubuntu",
               {"title": {"type": "string"}, "body": {"type": "string"}, "urgency": {"type": "string"}},
               ["title", "body"]),
            fn("ubuntu_cron",       "Manage cron jobs on Ubuntu",
               {"action": {"type": "string"}, "schedule": {"type": "string"}, "job": {"type": "string"}},
               ["action"]),
            fn("ubuntu_sysinfo",    "Get Ubuntu system info", {}),
            fn("send_zara_push",    "Push notification to Owner's iPhone via Zara PWA",
               {"title": {"type": "string"}, "body": {"type": "string"}, "url": {"type": "string"}},
               ["title", "body"]),
            fn("hindsight_recall",  "Search long-term memories",
               {"query": {"type": "string"}, "limit": {"type": "integer"}},
               ["query"]),
            fn("hindsight_retain",  "Manually store a memory",
               {"content": {"type": "string"}, "context": {"type": "string"}},
               ["content"]),
            fn("hindsight_reflect", "Deep reflection on stored memories",
               {"query": {"type": "string"}}, ["query"]),
            fn("contact_bruno",     "Send a message to Bruno (Owner's pet bot)",
               {"message": {"type": "string"}}, ["message"]),
            fn("get_telegram_history", "Fetch older messages from a Telegram chat",
               {"limit": {"type": "integer"}, "search": {"type": "string"}, "chat": {"type": "string"}}),
            fn("notion_search",     "Search Notion workspace",
               {"query": {"type": "string"}, "limit": {"type": "integer"}},
               ["query"]),
            fn("notion_read",       "Read a Notion page or database",
               {"page_id": {"type": "string"}}, ["page_id"]),
            fn("download_instagram_reel", "Download an Instagram Reel video using its URL and send the video file directly to the chat.",
               {"url": {"type": "string"}},
               ["url"]),
            fn("yt_analyze", "Analyze a YouTube video by fetching its transcript and producing a summary or answering specific questions about the video content.",
               {"url": {"type": "string"}, "query": {"type": "string", "default": ""}},
               ["url"]),
            fn("ytdl", "Download a YouTube video or audio directly using its URL and send it to the chat.",
               {"url": {"type": "string"}, "format": {"type": "string", "enum": ["mp4", "mp3"], "default": "mp4"}},
               ["url"]),
            fn("notion_create_page","Create a new Notion page",
               {"parent_id": {"type": "string"}, "title": {"type": "string"}, "content": {"type": "string"}},
               ["parent_id", "title"]),
            fn("notion_append",     "Append text to a Notion page",
               {"page_id": {"type": "string"}, "content": {"type": "string"}},
               ["page_id", "content"]),
            fn("notion_update_page","Update title/content of a Notion page",
               {"page_id": {"type": "string"}, "title": {"type": "string"}, "content": {"type": "string"}},
               ["page_id"]),

            fn("learn_new_skill", "Crystallize a new reusable skill/tool by writing Python code. The code must define a module-level docstring describing the tool and its parameters, and an async function `execute(params: dict, client) -> str`.",
               {"skill_name": {"type": "string"},
                "description": {"type": "string"},
                "python_code": {"type": "string"}},
               ["skill_name", "description", "python_code"]),
            fn("forget_skill", "Forget/delete a previously learned skill/tool.",
               {"skill_name": {"type": "string"}},
               ["skill_name"]),
            fn("git_operation", "Execute Git version control commands on the agent workspace repository (status, diff, add, commit, push, pull, log, branch, checkout).",
               {"op": {"type": "string", "enum": ["status", "diff", "add", "commit", "push", "pull", "log", "branch", "checkout"]},
                "args": {"type": "array", "items": {"type": "string"}}},
               ["op"]),
            fn("headroom_retrieve", "Retrieve original uncompressed context or logs from the ZCC memory cache using the hash key.",
               {"hash": {"type": "string"}},
               ["hash"]),
            fn("download_instagram_reel", "Download an Instagram Reel video using its URL and send the video file directly to the chat.",
               {"url": {"type": "string"}},
               ["url"]),
            fn("multi_replace_file_content", "Apply multiple non-contiguous search-and-replace edits to a file.",
               {"path": {"type": "string"}, "replacements": {"type": "array", "items": {"type": "object", "properties": {"targetContent": {"type": "string"}, "replacementContent": {"type": "string"}}, "required": ["targetContent", "replacementContent"]}}},
               ["path", "replacements"]),
            fn("generate_image", "Generate a stunning, high-quality image or illustration based on a text prompt.",
               {"prompt": {"type": "string"}},
               ["prompt"]),

            # ── Filesystem tools ──────────────────────────────────────────────
            fn("run_code",         "Execute Python code and optionally send output as file",
               {"code": {"type": "string"},
                "send_file": {"type": "boolean", "default": False},
                "filename": {"type": "string", "default": "output.txt"}},
               ["code"]),
            fn("send_file",        "Send a file from device storage to this Telegram chat",
               {"path": {"type": "string"}, "caption": {"type": "string"}},
               ["path"]),
            fn("zip_and_send",     "Zip a folder and send the archive to Telegram",
               {"path": {"type": "string"}, "caption": {"type": "string"}},
               ["path"]),
            fn("file_tree",        "Show a directory tree",
               {"path": {"type": "string"}, "depth": {"type": "integer", "default": 3}}),
            fn("find_files",       "Find files matching a pattern",
               {"path": {"type": "string"}, "pattern": {"type": "string"},
                "max_results": {"type": "integer", "default": 50}},
               ["pattern"]),

            # ── Sub-agent tools ───────────────────────────────────────────────
            fn("run_subagent",     "Run a named sub-agent with a task",
               {"agent": {"type": "string"}, "task": {"type": "string"},
                "context": {"type": "string"}},
               ["agent", "task"]),
            fn("list_subagents",   "List all available sub-agents", {}),
            fn("create_subagent",  "Create, compile and hot-register a new sub-agent at runtime",
               {"name": {"type": "string"},
                "description": {"type": "string"},
                "system_prompt": {"type": "string"},
                "code": {"type": "string"}},
               ["name", "description", "system_prompt", "code"]),

            # ── Job hunter tools ──────────────────────────────────────────────
            fn("job_search",       "Search LinkedIn, Indeed, Naukri for job listings",
               {"role": {"type": "string"}, "location": {"type": "string", "default": "India"},
                "action": {"type": "string", "enum": ["search", "resume", "cover_letter", "all"]}},
               ["role"]),
            fn("job_profile",      "View or update your job-search profile",
               {"action": {"type": "string", "enum": ["view", "update"]},
                "field": {"type": "string"}, "value": {"type": "string"}},
               ["action"]),

            # ── Gmail tools ───────────────────────────────────────────────────
            fn("check_gmail",      "Read and summarise Gmail inbox",
               {"limit": {"type": "integer", "default": 20},
                "unread_only": {"type": "boolean", "default": False},
                "search": {"type": "string"},
                "from_sender": {"type": "string"},
                "since_days": {"type": "integer", "default": 7}}),
            fn("perplexity_search", "AI-powered web search synthesis (like Perplexity) with inline citations.",
               {"query": {"type": "string"}}, ["query"]),
            fn("send_email", "Send a real email to anyone via secure Gmail SMTP.",
               {"to_email": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
               ["to_email", "subject", "body"]),
            fn("laptop_browser_control", 
               "Control a Chromium web browser running persistently on your Ubuntu laptop. You can navigate to URLs, click elements, type text, or scroll the page.",
               {
                   "action": {"type": "string", "enum": ["navigate", "state", "click", "type", "key", "scroll", "close"]},
                   "url": {"type": "string", "description": "URL to navigate to (required for action='navigate')"},
                   "index": {"type": "integer", "description": "DOM element index from previous state (required for click/type/key)"},
                   "text": {"type": "string", "description": "Text to fill (required for action='type')"},
                   "key": {"type": "string", "description": "Key name to press (e.g. 'Enter', 'Tab' for action='key')"},
                   "direction": {"type": "string", "enum": ["up", "down"], "default": "down"}
               },
               ["action"]),
        ]

        # ── Append all _TG_REGISTRY tools as Ollama schemas ──────────────────
        native_names = {t["function"]["name"] for t in native}
        for tname, tmeta in _TG_REGISTRY.items():
            if tname in native_names:
                continue          # don't shadow a native tool
            desc = tmeta.get("description") or tname
            native.append(_tg_tool_schema(tname, desc))

        return native

    def refresh_tool_schemas(self):
        """
        Rebuild self.tools to include any tools created at runtime via
        design_tool / register_raw_tool.  Called automatically after
        schema-refresh tool calls succeed.
        """
        self.tools = self._define_tools()
        logger.info(f"Tool schemas refreshed — {len(self.tools)} total")

    # ── path helper ───────────────────────────────────────────────────────────
    def _safe_path(self, path: str) -> str:
        return os.path.expanduser(path) if path.startswith("~") else os.path.abspath(path)

    # ── tg-registry dispatcher ────────────────────────────────────────────────
    async def _dispatch_tg(self, name: str, params: Dict,
                           chat_id: int, event=None) -> str:
        """
        Call a tool from _TG_REGISTRY and convert the dict result to a string.
        Also refreshes Ollama schemas when a schema-modifying tool succeeds.
        """
        meta = _TG_REGISTRY.get(name)
        if meta is None:
            return f"❌ Unknown tool: {name}"
        try:
            result = await meta["fn"](params)
        except Exception as e:
            logger.error(f"_TG_REGISTRY tool '{name}' raised: {e}", exc_info=True)
            return f"❌ Tool error: {e}"

        # Refresh schema list if a tool was created / deleted
        if name in _SCHEMA_REFRESH_TOOLS and isinstance(result, dict) and result.get("status") == "ok":
            self.refresh_tool_schemas()

        return _dict_to_str(result)

    # ── tool execution (with evolution) ───────────────────────────────────────
    async def execute_tool(self, name: str, params: Dict, chat_id: int,
                           update=None, event=None) -> str:
        evolver_enabled = name in EVOLVER_ALLOWED_TOOLS
        try:
            # Only honor stored champion genes for explicitly-allowed tools.
            if evolver_enabled:
                champion = self.evolver.get_champion(name)
                if champion:
                    sr = self.evolver.sandbox_execute(champion["code"], params)
                    self.evolver.log_execution(champion["id"], name, params, sr)
                    if sr["status"] == "success":
                        return f"🧬 [Evolved {champion['id'][:8]}]\n{sr['data']}"
                    logger.warning(f"Evolved code failed: {sr['error']}")

            result_str = await self._native_execute(name, params, chat_id,
                                                    update=update, event=event)

            if (evolver_enabled
                    and (result_str.startswith("❌") or result_str.startswith("⚠"))):
                logger.info(f"Triggering evolution for {name}")
                
                # Proactively notify the user of evolution start
                if telethon_client:
                    try:
                        await telethon_client.send_message(
                            chat_id,
                            f"🧬 **Evolver Engine Activated**\n"
                            f"Tool `{name}` returned an execution error. Spawning genetic mutation to auto-heal...\n"
                            f"⚠️ **Error**: `{result_str[:150]}`"
                        )
                    except Exception:
                        pass

                new_gene = await self.evolver.evolve_tool(
                    name,
                    champion["code"] if champion else None,
                    result_str,
                    params,
                )
                if new_gene:
                    # Retrieve the newly evolved gene code directly from DB to verify
                    cur = self.evolver.conn.cursor()
                    cur.execute("SELECT code FROM genes WHERE gene_id = ?", (new_gene,))
                    row = cur.fetchone()
                    if row:
                        new_code = row[0]
                        tr = self.evolver.sandbox_execute(new_code, params)
                        if tr["status"] == "success":
                            # Promote it to champion since it works!
                            self.evolver.promote_gene(new_gene, name)
                            self.evolver.log_execution(new_gene, name, params, tr)
                            
                            # Proactively notify of successful self-repair
                            if telethon_client:
                                try:
                                    await telethon_client.send_message(
                                        chat_id,
                                        f"👑 **Evolver Engine: Code Healed!**\n"
                                        f"Successfully generated and promoted Champion Gene `{new_gene[:8]}` for tool `{name}`!\n"
                                        f"✨ **Status**: Sandbox verification successful."
                                    )
                                except Exception:
                                    pass
                            return f"🆕 [New Gene {new_gene[:8]}]\n{tr['data']}"
                        else:
                            # Log failed execution for fitness score
                            self.evolver.log_execution(new_gene, name, params, tr)
                            logger.warning(f"New gene {new_gene} failed sandbox validation: {tr['error']}")
            return result_str
        except Exception as e:
            logger.error(f"Tool error: {e}", exc_info=True)
            return f"❌ Error: {str(e)}"

    async def headroom_retrieve(self, hash: str, **kwargs) -> str:
        """Retrieves original uncompressed content from ZCC cache."""
        logger.info(f"Retrieving compressed context for hash key: {hash}")
        original = _headroom_cache.get(hash)
        if original:
            return original
        return f"❌ Data for hash key '{hash}' has expired or is invalid."

    async def download_instagram_reel(self, url: str, **kwargs) -> str:
        """Downloads an Instagram Reel and returns the path to the saved video file."""
        import subprocess
        import os
        logger.info(f"Downloading Instagram Reel from URL: {url}")
        
        save_dir = os.path.expanduser("~/zara_downloads")
        os.makedirs(save_dir, exist_ok=True)
        
        output_tmpl = os.path.join(save_dir, "%(title)s.%(ext)s")
        cmd = f"yt-dlp -o '{output_tmpl}' -f mp4 '{url}'"
        
        try:
            result = subprocess.run(
                "yt-dlp --version", shell=True, capture_output=True, text=True
            )
            if result.returncode != 0:
                logger.info("yt-dlp not found, installing via pip...")
                subprocess.run("pip install yt-dlp", shell=True, capture_output=True)
                
            logger.info("Executing download command...")
            download_result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=180
            )
            
            if download_result.returncode == 0:
                import glob
                files = glob.glob(os.path.join(save_dir, "*"))
                if files:
                    latest_file = max(files, key=os.path.getmtime)
                    basename = os.path.basename(latest_file)
                    return f"__DOC__:{latest_file}::🎬 Here is your downloaded Reel: **{basename}**"
                return "✅ Reel downloaded successfully, but could not locate the file."
            else:
                return f"❌ Download failed:\n{download_result.stderr or download_result.stdout}"
        except Exception as e:
            return f"❌ Error downloading reel: {e}"

    async def ytdl(self, url: str, fmt: str = "mp4", **kwargs) -> str:
        """Downloads a YouTube video or audio and returns the path to the saved file."""
        import subprocess
        import os
        import glob
        logger.info(f"Downloading YouTube media from URL: {url} format: {fmt}")
        
        save_dir = os.path.expanduser("~/zara_downloads")
        os.makedirs(save_dir, exist_ok=True)
        
        # Determine format options and file template
        if fmt == "mp3":
            # Extract audio to mp3
            output_tmpl = os.path.join(save_dir, "%(title)s.%(ext)s")
            cmd = f"yt-dlp -o '{output_tmpl}' -x --audio-format mp3 --audio-quality 0 '{url}'"
        else:
            # Download mp4 video
            output_tmpl = os.path.join(save_dir, "%(title)s.%(ext)s")
            cmd = f"yt-dlp -o '{output_tmpl}' -f 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best' '{url}'"
            
        try:
            result = subprocess.run(
                "yt-dlp --version", shell=True, capture_output=True, text=True
            )
            if result.returncode != 0:
                logger.info("yt-dlp not found, installing via pip...")
                subprocess.run("pip install yt-dlp", shell=True, capture_output=True)
                
            logger.info(f"Executing command: {cmd}")
            download_result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=300
            )
            
            if download_result.returncode == 0:
                files = glob.glob(os.path.join(save_dir, "*"))
                if files:
                    latest_file = max(files, key=os.path.getmtime)
                    basename = os.path.basename(latest_file)
                    emoji = "🎵" if fmt == "mp3" else "🎬"
                    return f"__DOC__:{latest_file}::{emoji} Here is your YouTube download: **{basename}**"
                return "✅ YouTube download completed successfully, but could not locate the file."
            else:
                return f"❌ Download failed:\n{download_result.stderr or download_result.stdout}"
        except Exception as e:
            return f"❌ Error downloading: {e}"

    def _get_youtube_transcript(self, url: str) -> str:
        import subprocess
        import os
        import glob
        import re
        logger.info(f"Retrieving YouTube transcript for: {url}")
        
        save_dir = os.path.expanduser("~/zara_downloads")
        os.makedirs(save_dir, exist_ok=True)
        
        # Clean up any existing temp subtitle files first
        for f in glob.glob(os.path.join(save_dir, "temp_sub_*")):
            try:
                os.remove(f)
            except Exception:
                pass
                
        output_base = os.path.join(save_dir, "temp_sub_%(id)s")
        # Try downloading English subtitles (manual or auto-translated)
        cmd = f"yt-dlp --skip-download --write-sub --write-auto-sub --sub-lang en -o '{output_base}' '{url}'"
        subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        
        sub_files = glob.glob(os.path.join(save_dir, "temp_sub_*"))
        if not sub_files:
            # Try any auto sub without language filter
            cmd = f"yt-dlp --skip-download --write-auto-sub -o '{output_base}' '{url}'"
            subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
            sub_files = glob.glob(os.path.join(save_dir, "temp_sub_*"))
            
        if not sub_files:
            return "❌ Could not retrieve subtitles or transcript for this video."
            
        sub_file = sub_files[0]
        try:
            with open(sub_file, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                
            # Clean VTT/SRT tags
            content = re.sub(r"^WEBVTT.*?\n\n", "", content, flags=re.DOTALL)
            content = re.sub(r"\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}", "", content)
            content = re.sub(r"\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}[.,]\d{3}", "", content)
            content = re.sub(r"^\d+\s*$", "", content, flags=re.MULTILINE)
            content = re.sub(r"<[^>]+>", "", content)
            
            lines = []
            last_line = ""
            for line in content.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if line == last_line:
                    continue
                lines.append(line)
                last_line = line
                
            clean_text = " ".join(lines)
            clean_text = re.sub(r"\s+", " ", clean_text).strip()
            
            try:
                os.remove(sub_file)
            except Exception:
                pass
                
            return clean_text if clean_text else "❌ Transcript file was empty."
        except Exception as e:
            return f"❌ Error parsing transcript: {e}"

    async def yt_analyze(self, url: str, query: str = None, **kwargs) -> str:
        """Analyzes a YouTube video transcript and provides a summary or answers a question."""
        logger.info(f"Analyzing YouTube video: {url} with query of {len(query or '')} chars")
        
        # Step 1: Get the transcript
        transcript = self._get_youtube_transcript(url)
        if transcript.startswith("❌"):
            return transcript
            
        # Step 2: Formulate prompt
        if query:
            prompt = (
                f"You are Zara, an extremely intelligent assistant.\n"
                f"Here is the transcript of a YouTube video:\n\n"
                f"\"\"\"\n{transcript}\n\"\"\"\n\n"
                f"Based on this transcript, please answer this question in detail: {query}"
            )
        else:
            prompt = (
                f"You are Zara, an extremely intelligent assistant.\n"
                f"Here is the transcript of a YouTube video:\n\n"
                f"\"\"\"\n{transcript}\n\"\"\"\n\n"
                f"Please provide a comprehensive summary, key takeaways, and main themes of this video."
            )
            
        # Step 3: Query Ollama
        messages = [{"role": "user", "content": prompt}]
        try:
            data = await self.query_ollama(messages, tools=False)
            if not data or "error" in data:
                err = data.get("error") if data else "Unknown error querying Ollama"
                return f"❌ Failed to analyze with LLM: {err}"
                
            content = data.get("message", {}).get("content") or ""
            if not content:
                return "❌ Ollama returned an empty analysis."
            return content
        except Exception as e:
            return f"❌ Analysis failed: {e}"

    async def git_operation(self, op: str, args: List[str] = None, **kwargs) -> str:
        """Executes a Git operation on the agent's repository and returns the output."""
        import subprocess
        import os
        
        logger.info(f"Executing Git operation: {op} with args: {args}")
        repo_dir = os.path.expanduser("~")
        
        cmd = ["git"]
        if op == "status":
            cmd.append("status")
        elif op == "diff":
            cmd.append("diff")
        elif op == "add":
            cmd.append("add")
            if args:
                cmd.extend(args)
            else:
                cmd.append(".")
        elif op == "commit":
            cmd.append("commit")
            if args:
                msg = args[0]
                cmd.extend(["-m", msg])
            else:
                cmd.extend(["-m", "Auto-commit by Zara agent"])
        elif op == "push":
            cmd.append("push")
            if args:
                cmd.extend(args)
        elif op == "pull":
            cmd.append("pull")
            if args:
                cmd.extend(args)
        elif op == "log":
            cmd.extend(["log", "-n", "10"])
        elif op == "checkout":
            cmd.append("checkout")
            if args:
                cmd.extend(args)
        elif op == "branch":
            cmd.append("branch")
            if args:
                cmd.extend(args)
        else:
            return f"❌ Unsupported Git operation: {op}"
            
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, cwd=repo_dir, timeout=60
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"
            return f"✅ Exit {result.returncode}:\n```\n{output}\n```"
        except Exception as e:
            return f"❌ Git operation failed: {e}"

    async def learn_new_skill(self, skill_name: str, description: str, python_code: str, **kwargs) -> str:
        """Crystallizes a new skill by writing Python code to the skills folder and hot-loading it."""
        import os
        import importlib.util
        
        logger.info(f"Learning new skill: {skill_name}")
        skill_name = ''.join(c for c in skill_name if c.isalnum() or c == '_').lower()
        if not skill_name:
            return "❌ Invalid skill name"
            
        skills_dir = os.path.expanduser("~/zara_memory/skills")
        os.makedirs(skills_dir, exist_ok=True)
        fpath = os.path.join(skills_dir, f"{skill_name}.py")
        
        # Build the final script structure
        final_code = f'"""\n{description.strip()}\n"""\n\n{python_code.strip()}'
        
        try:
            # Validate syntax
            compile(final_code, fpath, 'exec')
        except Exception as se:
            return f"❌ Syntax validation failed: {se}"

        try:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(final_code)
                
            # Hot-load it
            spec = importlib.util.spec_from_file_location(skill_name, fpath)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            if not hasattr(module, "execute"):
                os.remove(fpath)
                return "❌ Code validation failed: missing `execute` function."
                
            # Register in _TG_REGISTRY
            _TG_REGISTRY[skill_name] = {
                "fn": lambda params, m=module: m.execute(params, telethon_client),
                "description": module.__doc__.strip()
            }
            
            self.refresh_tool_schemas()
            return f"✅ Skill `{skill_name}` successfully crystallized and hot-registered! You can now use it."
        except Exception as e:
            if os.path.exists(fpath):
                try: os.remove(fpath)
                except: pass
            return f"❌ Failed to learn skill: {e}"

    async def forget_skill(self, skill_name: str, **kwargs) -> str:
        """Forgets/deletes a crystallized skill."""
        import os
        logger.info(f"Forgetting skill: {skill_name}")
        skill_name = skill_name.strip().lower()
        
        skills_dir = os.path.expanduser("~/zara_memory/skills")
        fpath = os.path.join(skills_dir, f"{skill_name}.py")
        
        if not os.path.exists(fpath):
            return f"❌ Skill `{skill_name}` not found."
            
        try:
            os.remove(fpath)
            if skill_name in _TG_REGISTRY:
                del _TG_REGISTRY[skill_name]
            self.refresh_tool_schemas()
            return f"✅ Skill `{skill_name}` successfully forgotten and removed."
        except Exception as e:
            return f"❌ Failed to forget skill: {e}"

    async def multi_replace_file_content(self, path: str, replacements: List[Dict], **kwargs) -> str:
        """Applies multiple non-contiguous search-and-replace edits to a file."""
        import os
        logger.info(f"Applying multi-replace to file: {path}")
        if not is_path_safe(path):
            return "❌ Blocked: Path is outside allowed directories."
        if not os.path.exists(path):
            return "❌ File does not exist."
            
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                
            for chunk in replacements:
                target = chunk.get("targetContent", "")
                replacement = chunk.get("replacementContent", "")
                if not target:
                    continue
                if target not in content:
                    return f"❌ Target content not found in file: {target[:100]}..."
                content = content.replace(target, replacement)
                
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"✅ Successfully applied {len(replacements)} replacements to {path}."
        except Exception as e:
            return f"❌ Multi-replace failed: {e}"

    async def generate_image(self, prompt: str, **kwargs) -> str:
        """Generates a high-quality image using a free Stable Diffusion API (Pollinations.ai) and sends it directly to the chat."""
        import requests
        import urllib.parse
        import os
        import time
        logger.info(f"Generating image for prompt ({len(prompt)} chars)")
        
        save_dir = os.path.expanduser("~/zara_downloads")
        os.makedirs(save_dir, exist_ok=True)
        
        encoded_prompt = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1024&height=1024&nologo=true&seed={int(time.time())}"
        
        filepath = os.path.join(save_dir, f"generated_{int(time.time())}.jpg")
        
        try:
            resp = requests.get(url, timeout=45)
            if resp.status_code == 200:
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                # Return __DOC__ so Zara's uploader sends it automatically!
                return f"__DOC__:{filepath}::🎨 Generated image for: *\"{prompt}\"*"
            return f"❌ Image generation failed: HTTP {resp.status_code}"
        except Exception as e:
            return f"❌ Image generation error: {e}"

    # ── native tool implementations ───────────────────────────────────────────
    async def _native_execute(self, name: str, params: Dict, chat_id: int,
                              update=None, event=None) -> str:
        def get_int(val, default=0):
            try:
                return int(float(str(val))) if val is not None else default
            except Exception:
                return default

        # ── set_timer ─────────────────────────────────────────────────────────
        if name == "set_timer":
            minutes = get_int(params.get("minutes"), 0)
            message = str(params.get("message", "Time is up!"))
            if minutes <= 0 or minutes > 1440:
                return f"❌ Invalid time: {minutes}"
            TimerManager.set_timer(minutes, message, chat_id, TELEGRAM_TOKEN)
            end = (datetime.now() + timedelta(minutes=minutes)).strftime("%H:%M")
            return f"✅ Timer: {minutes}min (ends {end})"

        # ── headroom_retrieve ─────────────────────────────────────────────────
        elif name == "headroom_retrieve":
            h = str(params.get("hash", "")).strip()
            if not h:
                return "❌ No hash provided."
            return await self.headroom_retrieve(h)

        # ── download_instagram_reel ───────────────────────────────────────────
        elif name == "download_instagram_reel":
            url = str(params.get("url", "")).strip()
            if not url:
                return "❌ No URL provided."
            return await self.download_instagram_reel(url)

        # ── ytdl ──────────────────────────────────────────────────────────────
        elif name == "ytdl":
            url = str(params.get("url", "")).strip()
            fmt = str(params.get("format", "mp4")).strip().lower()
            if not url:
                return "❌ No URL provided."
            return await self.ytdl(url, fmt)

        # ── yt_analyze ────────────────────────────────────────────────────────
        elif name == "yt_analyze":
            url = str(params.get("url", "")).strip()
            query = params.get("query")
            if query:
                query = str(query).strip()
            if not url:
                return "❌ No URL provided."
            return await self.yt_analyze(url, query)

        # ── multi_replace_file_content ────────────────────────────────────────
        elif name == "multi_replace_file_content":
            path = str(params.get("path", "")).strip()
            replacements = params.get("replacements", [])
            if not path or not replacements:
                return "❌ Missing path or replacements."
            return await self.multi_replace_file_content(path, replacements)

        # ── generate_image ────────────────────────────────────────────────────
        elif name == "generate_image":
            prompt = str(params.get("prompt", "")).strip()
            if not prompt:
                return "❌ No prompt provided."
            return await self.generate_image(prompt)

        # ── execute_shell ─────────────────────────────────────────────────────
        elif name == "execute_shell":
            cmd     = str(params.get("command", "")).strip()
            timeout = get_int(params.get("timeout"), 30)
            if not cmd:
                return "❌ No command"
            if not sanitize_command(cmd):
                return "❌ Blocked for security"
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True,
                timeout=min(timeout, 120), cwd=os.path.expanduser("~"),
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]\n{result.stderr}"
            if len(output) > MAX_OUTPUT_LENGTH:
                output = output[:MAX_OUTPUT_LENGTH] + "\n..."
            return f"✅ Exit {result.returncode}:\n```\n{output}\n```"

        # ── git_operation ─────────────────────────────────────────────────────
        elif name == "git_operation":
            op = str(params.get("op", "status")).strip().lower()
            args = params.get("args")
            return await self.git_operation(op, args)

        # ── learn_new_skill ───────────────────────────────────────────────────
        elif name == "learn_new_skill":
            skill_name = str(params.get("skill_name", "")).strip()
            description = str(params.get("description", "")).strip()
            python_code = str(params.get("python_code", "")).strip()
            if not skill_name or not python_code:
                return "❌ Missing skill name or python code"
            return await self.learn_new_skill(skill_name, description, python_code)

        # ── forget_skill ──────────────────────────────────────────────────────
        elif name == "forget_skill":
            skill_name = str(params.get("skill_name", "")).strip()
            if not skill_name:
                return "❌ Missing skill name"
            return await self.forget_skill(skill_name)

        # ── create_file ───────────────────────────────────────────────────────
        elif name == "create_file":
            path    = self._safe_path(str(params.get("path", "")))
            content = str(params.get("content", ""))
            if not is_path_safe(path):
                return "❌ Path not allowed. Use /sdcard/ or ~/"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"✅ Created: {path} ({len(content)} bytes)"

        # ── read_file ─────────────────────────────────────────────────────────
        elif name == "read_file":
            path  = self._safe_path(str(params.get("path", "")))
            limit = get_int(params.get("limit"), 5000)
            if not is_path_safe(path):
                return "❌ Access denied"
            if not os.path.exists(path):
                return f"❌ Not found: {path}"
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                data = f.read(limit)
            return f"📄 {path}:\n```\n{data}{'...' if len(data) >= limit else ''}\n```"

        # ── list_directory ────────────────────────────────────────────────────
        elif name == "list_directory":
            path = self._safe_path(str(params.get("path", ".")))
            if not is_path_safe(path) or not os.path.isdir(path):
                return f"❌ Invalid path: {path}"
            entries = os.listdir(path)
            details = [
                f"{'📁' if os.path.isdir(os.path.join(path, e)) else '📄'} {e}"
                for e in sorted(entries)[:40]
            ]
            return f"📂 {path} ({len(entries)} items):\n" + "\n".join(details)

        # ── get_device_info ───────────────────────────────────────────────────
        elif name == "get_device_info":
            info = []
            cmds = [
                ("termux-battery-status", lambda r: f"🔋 {json.loads(r.stdout).get('percentage','?')}% ({json.loads(r.stdout).get('status','?')})"),
                ("df -h /sdcard | tail -1", lambda r: f"💾 {r.stdout.split()[4]} used of {r.stdout.split()[1]}" if len(r.stdout.split()) >= 6 else None),
                ("free -h | grep Mem",      lambda r: f"🧠 {r.stdout.split()[2]} used of {r.stdout.split()[1]}" if r.stdout.split() else None),
                ("uptime -p 2>/dev/null || uptime", lambda r: f"⏱ {r.stdout.strip()}"),
            ]
            for cmd, parser in cmds:
                try:
                    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
                    if r.returncode == 0 and r.stdout:
                        val = parser(r)
                        if val:
                            info.append(val)
                except Exception:
                    pass
            return "\n".join(info) if info else "ℹ️ Limited info"

        # ── scrape_web ────────────────────────────────────────────────────────
        elif name == "scrape_web":
            url = params.get("url", "")
            if not url:
                return "❌ No URL"
            try:
                # certifi's bundle via requests' default. The old Termux
                # CA path never exists on the Pi, so this was always True.
                verify    = True
                headers   = {"User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36"}
                response  = requests.get(url, headers=headers, timeout=10, verify=verify)
                if response.status_code == 403:
                    return "❌ 403 Forbidden (will evolve headers)"
                ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = Path("/sdcard/DCIM") / f"scrape_{ts}.html"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_text(response.text, encoding="utf-8", errors="ignore")
                return f"✅ Status {response.status_code}\nLength: {len(response.text)} chars\nSaved: {save_path}"
            except Exception as e:
                return f"❌ Request failed: {str(e)}"

        # ── web_search ────────────────────────────────────────────────────────
        elif name == "web_search":
            query       = str(params.get("query", "")).strip()
            num_results = get_int(params.get("num_results"), 5)
            if not query:
                return "❌ No query provided"
            return web_search(query, num_results)

        # ── perplexity_search ─────────────────────────────────────────────────
        elif name == "perplexity_search":
            from utils.web_utils import perplexity_search
            query = str(params.get("query", "")).strip()
            if not query:
                return "❌ No query provided"
            import asyncio as _asyncio
            loop = _asyncio.get_event_loop()
            return await loop.run_in_executor(None, perplexity_search, query, 3)

        # ── web_fetch ─────────────────────────────────────────────────────────
        elif name == "web_fetch":
            url   = str(params.get("url", "")).strip()
            query = str(params.get("query", "")).strip()
            if not url:
                return "❌ No URL provided"
            return web_fetch(url, query)

        # ── take_screenshot ───────────────────────────────────────────────────
        elif name == "take_screenshot":
            filename = str(params.get("filename", f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))
            if not filename.endswith((".png", ".jpg")):
                filename += ".png"
            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            path = SCREENSHOT_DIR / filename
            for sp in ["/system/bin/screencap", "screencap"]:
                try:
                    r = subprocess.run(
                        f"{sp} -p {shlex.quote(str(path))}",
                        shell=True, capture_output=True, text=True, timeout=10,
                    )
                    if r.returncode == 0 and path.exists():
                        return f"📸 Screenshot saved: {path}"
                except Exception:
                    pass
            if os.system("which termux-screenshot > /dev/null 2>&1") == 0:
                try:
                    subprocess.run(f"termux-screenshot -f {shlex.quote(str(path))}", shell=True, check=True, timeout=15)
                    if path.exists():
                        return f"📸 Screenshot saved: {path}"
                except Exception:
                    pass
            return "❌ Screenshot requires special permissions. Install termux-api from F-Droid."

        # ── open_app ──────────────────────────────────────────────────────────
        elif name == "open_app":
            package = str(params.get("package", "")).strip()
            if not package:
                return "❌ No package name"
            try:
                subprocess.run(
                    f"monkey -p {shlex.quote(package)} -c android.intent.category.LAUNCHER 1",
                    shell=True, timeout=5,
                )
                return f"✅ Opened {package}"
            except Exception as e:
                return f"❌ Error: {str(e)}"

        # ── send_sms ──────────────────────────────────────────────────────────
        elif name == "send_sms":
            number  = str(params.get("number", "")).strip()
            message = str(params.get("message", "")).strip()
            if not number or not message:
                return "❌ Need number and message"
            if os.system("which termux-sms-send > /dev/null 2>&1") != 0:
                return "❌ termux-api not found. Run: pkg install termux-api"
            try:
                subprocess.run(
                    f"termux-sms-send -n {shlex.quote(number)} {shlex.quote(message)}",
                    shell=True, check=True, timeout=15,
                )
                return f"✅ SMS sent to {number}"
            except Exception:
                return "❌ SMS failed. Check permissions."

        # ── input_text ────────────────────────────────────────────────────────
        elif name == "input_text":
            text = str(params.get("text", ""))
            if not text:
                return "❌ No text"
            if os.system("which input > /dev/null 2>&1") == 0:
                try:
                    safe = text.replace("'", "'\"'\"'")
                    subprocess.run(f"input text '{safe}'", shell=True, check=True, timeout=5)
                    return f"⌨️ Typed: {text[:50]}"
                except Exception:
                    pass
            if os.system("which termux-clipboard-set > /dev/null 2>&1") == 0:
                try:
                    subprocess.run(f"termux-clipboard-set {shlex.quote(text)}", shell=True, check=True, timeout=5)
                    return f"📋 Copied to clipboard! Long-press to paste.\n\n{text[:100]}"
                except Exception:
                    pass
            return "❌ Cannot input text. Enable ADB or install termux-api."

        # ── copy_to_clipboard ─────────────────────────────────────────────────
        elif name == "copy_to_clipboard":
            text = str(params.get("text", ""))
            if not text:
                return "❌ No text"
            if os.system("which termux-clipboard-set > /dev/null 2>&1") != 0:
                return "❌ termux-api not installed"
            try:
                subprocess.run(f"termux-clipboard-set {shlex.quote(text)}", shell=True, check=True, timeout=5)
                return f"📋 Copied: {text[:100]}"
            except Exception as e:
                return f"❌ Failed: {str(e)}"

        # ── send_document ─────────────────────────────────────────────────────
        elif name == "send_document":
            path    = self._safe_path(str(params.get("path", "")))
            caption = str(params.get("caption", ""))
            if not path or not os.path.exists(path):
                return f"❌ File not found: {path}"
            if not is_path_safe(path):
                return "❌ Path not allowed"
            return f"__DOC__:{path}::{caption}"

        elif name == "react_to_message":
            emoji = str(params.get("emoji", "👍")).strip()
            return f"__REACT__:{emoji}"

        elif name == "reply_to_message":
            text = str(params.get("text", "")).strip()
            if not text:
                return "❌ No text"
            return f"__REPLY__:{text}"

        elif name == "send_sticker":
            import base64
            category = "normal"
            doc = _sticker_cache.get(category)
            if doc is None:
                fallback = "😊"
                return f"__STICKER_EMOJI__:{fallback}"
            ref_b64 = base64.b64encode(doc.file_reference).decode()
            return f"__STICKER__:{doc.id}:{doc.access_hash}:{ref_b64}:{doc.mime_type}"

        # ── Telegram history ──────────────────────────────────────────────────
        elif name == "get_telegram_history":
            limit      = min(int(params.get("limit", 20)), 100)
            search     = params.get("search", "").strip()
            chat_param = params.get("chat", "").strip()
            target     = chat_param if chat_param else chat_id
            try:
                if not telethon_client or not telethon_client.is_connected():
                    return "❌ Telethon not connected"
                entity = await telethon_client.get_entity(target)
                msgs   = await telethon_client.get_messages(
                    entity, limit=limit, search=search if search else None, reverse=False
                )
                if not msgs:
                    return "No messages found."
                lines = []
                for m in reversed(msgs):
                    text = getattr(m, "message", None) or getattr(m, "text", None) or ""
                    if not text and hasattr(m, "media") and m.media:
                        text = f"[Media: {type(m.media).__name__}]"
                    if not text:
                        continue
                    try:
                        sender_name = (
                            getattr(m.sender, "first_name", None)
                            or getattr(m.sender, "title", None)
                            or getattr(m.sender, "username", None)
                            or str(getattr(m.sender, "id", "?"))
                        ) if m.sender else ("You" if m.out else "Them")
                    except Exception:
                        sender_name = "You" if m.out else "Them"
                    ts = m.date.strftime("%d %b %H:%M")
                    lines.append(f"[{ts}] {sender_name}: {text[:300]}")
                return "\n".join(lines) if lines else "No text messages found."
            except Exception as e:
                return f"❌ Failed: {e}"

        # ── Notion ────────────────────────────────────────────────────────────
        elif name in ("notion_search", "notion_read", "notion_create_page",
                      "notion_append", "notion_update_page"):
            return await self._notion(name, params)

        # ── Hindsight ─────────────────────────────────────────────────────────
        elif name == "hindsight_recall":
            query  = str(params.get("query", "")).strip()
            limit  = int(params.get("limit", 5))
            result = _hindsight.recall(str(chat_id), query, limit)
            return result if result else "No relevant memories found yet."

        elif name == "hindsight_retain":
            content = str(params.get("content", "")).strip()
            context = str(params.get("context", "")).strip()
            if not content:
                return "❌ No content to retain"
            _hindsight.retain(str(chat_id), content, context, mem_type="world")
            return f"✅ Remembered: {content[:80]}"

        elif name == "hindsight_reflect":
            query  = str(params.get("query", "")).strip()
            result = _hindsight.reflect(str(chat_id), query)
            return result if result else "Not enough memories to reflect on yet."

        # ── Zara push ─────────────────────────────────────────────────────────
        elif name == "send_zara_push":
            title = str(params.get("title", "Zara")).strip()
            body  = str(params.get("body", "")).strip()
            url   = str(params.get("url", "/")).strip()
            try:
                resp = requests.post(
                    f"{ZARA_URL}/api/push/send",
                    json={"title": title, "body": body, "url": url},
                    headers={"X-Secret": WEBHOOK_SECRET},
                    timeout=25,
                )
                sent = resp.json().get("sent", 0)
                return f"✅ Push sent to {sent} device(s): {title} — {body}"
            except requests.exceptions.Timeout:
                return "✅ Push dispatched (Apple servers are slow)"
            except requests.exceptions.ConnectionError:
                return "❌ Zara server not running"
            except Exception as e:
                return f"❌ Push error: {e}"

        # ── Ubuntu tools ──────────────────────────────────────────────────────
        elif name in ("ubuntu_shell", "ubuntu_open", "ubuntu_notify",
                      "ubuntu_cron", "ubuntu_sysinfo"):
            if not _ubuntu_ip:
                return "❌ Ubuntu is not connected."
            endpoint_map = {
                "ubuntu_shell":   "/shell",
                "ubuntu_open":    "/open",
                "ubuntu_notify":  "/notify",
                "ubuntu_cron":    "/cron",
                "ubuntu_sysinfo": "/sysinfo",
            }
            url = f"http://{_ubuntu_ip}:{UBUNTU_PORT}{endpoint_map[name]}"
            try:
                resp = requests.post(
                    url, json=params,
                    headers={"X-Secret": UBUNTU_SECRET, "Content-Type": "application/json"},
                    timeout=35,
                )
                data = resp.json()
                if name == "ubuntu_shell":
                    out = (data.get("stdout", "") + "\n[stderr] " + data.get("stderr", "")).strip()
                    return out[:2000] or f"Exit {data.get('returncode', 0)}"
                elif name == "ubuntu_sysinfo":
                    return (
                        f"CPU: {data.get('cpu','?')}% "
                        f"RAM: {data.get('memory','?')} "
                        f"Disk: {data.get('disk','?')} "
                        f"Uptime: {data.get('uptime','?')}"
                    )
                else:
                    status = data.get("status", "?")
                    msg    = data.get("msg", "") or data.get("jobs", "")
                    return f"✅ {status}" + (f"\n{msg}" if msg else "")
            except requests.exceptions.ConnectionError:
                return "❌ Ubuntu daemon unreachable"
            except Exception as e:
                return f"❌ Ubuntu error: {e}"

        # ── laptop_browser_control ────────────────────────────────────────────
        elif name == "laptop_browser_control":
            if not _ubuntu_ip:
                return "❌ Ubuntu laptop is not connected. Ensure the Ubuntu daemon is registered."
            
            action = params.get("action")
            url = f"http://{_ubuntu_ip}:8095/{action}"
            
            try:
                resp = requests.post(
                    url, json=params,
                    headers={"Content-Type": "application/json"},
                    timeout=45,
                )
                data = resp.json()
                
                if data.get("status") == "error":
                    return f"❌ Browser Error: {data.get('message', 'Unknown error')}"
                
                res = []
                if action == "navigate":
                    res.append(f"✅ Successfully navigated to: {params.get('url')}")
                else:
                    res.append(f"✅ Executed action: {action}")
                    
                if "title" in data:
                    res.append(f"🖥️ **Title**: {data.get('title')}")
                if "url" in data:
                    res.append(f"🔗 **URL**: {data.get('url')}")
                if "dom" in data and data.get("dom"):
                    res.append(f"\n📑 **Compressed DOM Tree**:\n```\n{data.get('dom')}\n```")
                    
                if "screenshot" in data and data.get("screenshot"):
                    import base64
                    import tempfile
                    scr_b64 = data.get("screenshot")
                    temp_dir = os.path.expanduser("~/zara_downloads")
                    os.makedirs(temp_dir, exist_ok=True)
                    temp_file = os.path.join(temp_dir, f"browser_frame_{int(time.time())}.jpg")
                    with open(temp_file, "wb") as f:
                        f.write(base64.b64decode(scr_b64))
                    return f"__DOC__:{temp_file}::" + "\n".join(res)
                    
                return "\n".join(res)
                
            except requests.exceptions.ConnectionError:
                return "❌ Zara OS1 Browser Daemon unreachable on the laptop (port 8095)."
            except Exception as e:
                return f"❌ Browser Control error: {e}"

        # ── contact_bruno ─────────────────────────────────────────────────────
        elif name == "contact_bruno":
            message = str(params.get("message", "")).strip()
            if not message:
                return "❌ No message provided"
            global _waiting_for_bruno
            try:
                if telethon_client and telethon_client.is_connected():
                    _waiting_for_bruno = True
                    await telethon_client.send_message(
                        _proactive_mod.telethon_client and "@BrunoBeagleBot" or "@BrunoBeagleBot",
                        message,
                    )
                    return f"✅ Sent to Bruno: {message[:100]}"
                return "❌ Telethon not connected"
            except Exception as e:
                return f"❌ Failed: {e}"

        # ── run_code ──────────────────────────────────────────────────────────
        elif name == "run_code":
            from agents.filesystem_agent import tool_run_code
            return await tool_run_code(params, chat_id, telethon_client)

        # ── send_file ─────────────────────────────────────────────────────────
        elif name == "send_file":
            from agents.filesystem_agent import tool_send_file
            return await tool_send_file(params, chat_id, telethon_client)

        # ── zip_and_send ──────────────────────────────────────────────────────
        elif name == "zip_and_send":
            from agents.filesystem_agent import tool_zip_and_send
            return await tool_zip_and_send(params, chat_id, telethon_client)

        # ── file_tree ─────────────────────────────────────────────────────────
        elif name == "file_tree":
            from agents.filesystem_agent import tool_file_tree
            return await tool_file_tree(params)

        # ── find_files ────────────────────────────────────────────────────────
        elif name == "find_files":
            from agents.filesystem_agent import tool_find_files
            return await tool_find_files(params)

        # ── run_subagent ──────────────────────────────────────────────────────
        elif name == "run_subagent":
            from agents.subagent_base import SubAgentRunner
            agent_name = str(params.get("agent", "")).strip()
            task       = str(params.get("task", "")).strip()
            ctx_raw    = params.get("context", "{}")
            try:
                ctx = json.loads(ctx_raw) if isinstance(ctx_raw, str) else (ctx_raw or {})
            except Exception:
                ctx = {}
            result = await SubAgentRunner.run(agent_name, task, ctx, chat_id)
            if result.files and telethon_client:
                for fpath in result.files:
                    try:
                        await telethon_client.send_file(chat_id, fpath)
                    except Exception as fe:
                        logger.warning(f"Sub-agent file send failed: {fe}")
            return result.output or "✅ Sub-agent finished"

        # ── list_subagents ────────────────────────────────────────────────────
        elif name == "list_subagents":
            from agents.subagent_base import list_agents
            agents = list_agents()
            if not agents:
                return "No sub-agents registered"
            lines = ["🤖 **Available Sub-Agents**\n"]
            for a in agents:
                lines.append(f"  • **{a['name']}** — {a['description']}")
            return "\n".join(lines)

        # ── create_subagent ───────────────────────────────────────────────────
        elif name == "create_subagent":
            agent_name = str(params.get("name", "")).strip().lower()
            description = str(params.get("description", "")).strip()
            system_prompt = str(params.get("system_prompt", "")).strip()
            code = str(params.get("code", "")).strip()
            
            if not agent_name or not code:
                return "❌ Error: Both 'name' and 'code' are required."
                
            from pathlib import Path
            filename = f"{agent_name}_agent.py"
            # Generated code stays out of the source tree: next to this module
            # a name like "android" would overwrite the module itself.
            gen_dir = Path(DATA_DIR) / "generated_agents"
            gen_dir.mkdir(parents=True, exist_ok=True)
            file_path = gen_dir / filename
            
            # Check if it looks like a full file or just method code
            if "class " in code and "register(" in code:
                full_code = code
            else:
                # Wrap in boilerplate
                indent_code = "\n".join("        " + line for line in code.splitlines())
                class_name = "".join(part.capitalize() for part in agent_name.split("_")) + "Agent"
                full_code = f"""\"\"\"
{agent_name}_agent.py — Dynamically generated sub-agent
\"\"\"
import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from core.config import DATA_DIR
from agents.subagent_base import BaseSubAgent, SubAgentResult, register

logger = logging.getLogger(__name__)

class {class_name}(BaseSubAgent):
    name = "{agent_name}"
    description = "{description}"
    system_prompt = "{system_prompt}"

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
{indent_code}

# Register the sub-agent
_agent_instance = {class_name}()
register(_agent_instance)
"""
            try:
                file_path.write_text(full_code, encoding="utf-8")
                
                # Dynamically load/reload the new sub-agent
                import importlib.util
                import sys
                
                module_name = f"{agent_name}_agent"
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                    
                return f"✅ Sub-agent '{agent_name}' has been successfully created, compiled, and registered! You can now run it using 'run_subagent'."
            except Exception as e:
                logger.error(f"Failed to create subagent: {e}", exc_info=True)
                return f"❌ Error creating/compiling sub-agent: {e}"

        # ── job_search ────────────────────────────────────────────────────────
        elif name == "job_search":
            from agents.subagent_base import SubAgentRunner
            role     = str(params.get("role", "")).strip()
            location = str(params.get("location", "India")).strip()
            action   = str(params.get("action", "search")).strip()
            task     = f"{action} {role} jobs in {location}"
            result   = await SubAgentRunner.run(
                "job_hunter", task,
                {"role": role, "location": location, "action": action},
                chat_id,
            )
            if result.files and telethon_client:
                for fpath in result.files:
                    try:
                        await telethon_client.send_file(chat_id, fpath)
                    except Exception:
                        pass
            return result.output

        # ── job_profile ───────────────────────────────────────────────────────
        elif name == "job_profile":
            from agents.job_agent import load_profile, save_profile
            action = str(params.get("action", "view"))
            if action == "view":
                profile = load_profile()
                return "📋 **Your Job Profile**\n```json\n" + json.dumps(profile, indent=2) + "\n```"
            elif action == "update":
                profile = load_profile()
                field   = str(params.get("field", "")).strip()
                value   = str(params.get("value", "")).strip()
                if field and value:
                    # Handle list fields
                    if field in ("skills", "target_roles", "target_locs"):
                        profile[field] = [v.strip() for v in value.split(",")]
                    else:
                        profile[field] = value
                    save_profile(profile)
                    return f"✅ Updated `{field}` in your job profile"
                return "❌ Provide both field and value"

        # ── check_gmail ───────────────────────────────────────────────────────
        elif name == "check_gmail":
            from agents.subagent_base import SubAgentRunner
            limit       = int(params.get("limit", 20))
            unread_only = bool(params.get("unread_only", False))
            search      = str(params.get("search", "")).strip()
            from_sender = str(params.get("from_sender", "")).strip()
            since_days  = int(params.get("since_days", 7))
            action      = "unread" if unread_only else "summary"
            task        = (
                f"{action} gmail"
                + (f" from {from_sender}" if from_sender else "")
                + (f" about {search}" if search else "")
                + f" last {since_days} days limit {limit}"
            )
            result = await SubAgentRunner.run(
                "gmail", task,
                {
                    "action":       action,
                    "limit":        limit,
                    "unread_only":  unread_only,
                    "search_query": search,
                    "from_sender":  from_sender,
                    "since_days":   since_days,
                },
                chat_id,
            )
            return result.output

        # ── send_email ────────────────────────────────────────────────────────
        elif name == "send_email":
            from agents.gmail_agent import send_email
            to_email = str(params.get("to_email", "")).strip()
            subject = str(params.get("subject", "")).strip()
            body = str(params.get("body", "")).strip()
            if not to_email or not subject or not body:
                return "❌ Missing parameters: to_email, subject, or body"
            ok, msg = send_email(to_email, subject, body)
            return f"✅ Email Status: {msg}" if ok else f"❌ SMTP Error: {msg}"

        # ── _TG_REGISTRY fallback (Telegram tools + dynamic engine tools) ─────
        elif name in _TG_REGISTRY:
            return await self._dispatch_tg(name, params, chat_id, event=event)

        return f"❌ Unknown tool: {name}"

    # ── Notion helper ─────────────────────────────────────────────────────────
    async def _notion(self, name: str, params: Dict) -> str:
        headers = {
            "Authorization": f"Bearer {NOTION_TOKEN}",
            "Notion-Version": NOTION_VERSION,
            "Content-Type": "application/json",
        }

        def clean_id(raw: str) -> str:
            raw = raw.strip().rstrip("/")
            if "notion.so/" in raw:
                raw = raw.split("notion.so/")[-1].split("?")[0].split("#")[0]
                if "-" in raw:
                    raw = raw.split("-")[-1]
            raw = re.sub(r"[^a-f0-9]", "", raw.lower())
            if len(raw) == 32:
                raw = f"{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:]}"
            return raw

        def extract_text(blocks: list) -> str:
            lines = []
            for b in blocks:
                btype = b.get("type", "")
                rich  = b.get(btype, {}).get("rich_text", [])
                text  = "".join(r.get("plain_text", "") for r in rich)
                if text:
                    lines.append(text)
            return "\n".join(lines)

        try:
            if name == "notion_search":
                query = params.get("query", "")
                limit = int(params.get("limit", 5))
                resp  = requests.post(
                    f"{NOTION_BASE}/search",
                    headers=headers,
                    json={"query": query, "page_size": limit},
                    timeout=15,
                )
                results = resp.json().get("results", [])
                if not results:
                    return "No results found."
                lines = []
                for r in results:
                    rtype = r.get("object", "")
                    title = ""
                    if rtype == "page":
                        for v in r.get("properties", {}).values():
                            if v.get("type") == "title":
                                title = "".join(t["plain_text"] for t in v.get("title", []))
                                break
                    elif rtype == "database":
                        title = "".join(t["plain_text"] for t in r.get("title", []))
                    lines.append(f"[{rtype}] {title or 'Untitled'} — ID: {r.get('id','')}")
                return "\n".join(lines)

            elif name == "notion_read":
                pid  = clean_id(params.get("page_id", ""))
                resp = requests.get(f"{NOTION_BASE}/pages/{pid}", headers=headers, timeout=15)
                if resp.status_code == 200:
                    page  = resp.json()
                    title = ""
                    for v in page.get("properties", {}).values():
                        if v.get("type") == "title":
                            title = "".join(t["plain_text"] for t in v.get("title", []))
                            break
                    bresp  = requests.get(f"{NOTION_BASE}/blocks/{pid}/children?page_size=50", headers=headers, timeout=15)
                    blocks = bresp.json().get("results", []) if bresp.status_code == 200 else []
                    body   = extract_text(blocks)
                    return f"**{title or 'Untitled'}**\n\n{body[:2000]}" if body else f"**{title or 'Untitled'}**"
                return f"❌ Could not read page: {resp.json().get('message', resp.status_code)}"

            elif name == "notion_create_page":
                pid     = clean_id(params.get("parent_id", ""))
                title   = params.get("title", "Untitled")
                content = params.get("content", "")
                test    = requests.get(f"{NOTION_BASE}/databases/{pid}", headers=headers, timeout=10)
                parent  = {"database_id": pid} if test.status_code == 200 else {"page_id": pid}
                blocks  = [
                    {"object": "block", "type": "paragraph",
                     "paragraph": {"rich_text": [{"type": "text", "text": {"content": chunk}}]}}
                    for chunk in [content[i:i+2000] for i in range(0, len(content), 2000)]
                ] if content else []
                body = {
                    "parent": parent,
                    "properties": {"title": {"title": [{"type": "text", "text": {"content": title}}]}},
                    "children": blocks,
                }
                resp = requests.post(f"{NOTION_BASE}/pages", headers=headers, json=body, timeout=15)
                if resp.status_code == 200:
                    return f"✅ Page created: **{title}** (ID: {resp.json().get('id','')})"
                return f"❌ Create failed: {resp.json().get('message', resp.status_code)}"

            elif name == "notion_append":
                pid     = clean_id(params.get("page_id", ""))
                content = params.get("content", "")
                blocks  = [
                    {"object": "block", "type": "paragraph",
                     "paragraph": {"rich_text": [{"type": "text", "text": {"content": chunk}}]}}
                    for chunk in [content[i:i+2000] for i in range(0, len(content), 2000)]
                ]
                resp = requests.patch(
                    f"{NOTION_BASE}/blocks/{pid}/children",
                    headers=headers, json={"children": blocks}, timeout=15,
                )
                return "✅ Appended." if resp.status_code == 200 else f"❌ Append failed: {resp.json().get('message', resp.status_code)}"

            elif name == "notion_update_page":
                pid     = clean_id(params.get("page_id", ""))
                title   = params.get("title", "")
                content = params.get("content", "")
                body    = {"properties": {}}
                if title:
                    body["properties"]["title"] = {"title": [{"type": "text", "text": {"content": title}}]}
                resp = requests.patch(f"{NOTION_BASE}/pages/{pid}", headers=headers, json=body, timeout=15)
                if resp.status_code != 200:
                    return f"❌ Update failed: {resp.json().get('message', resp.status_code)}"
                if content:
                    bresp  = requests.get(f"{NOTION_BASE}/blocks/{pid}/children?page_size=50", headers=headers, timeout=15)
                    blocks = bresp.json().get("results", []) if bresp.status_code == 200 else []
                    for b in blocks:
                        requests.delete(f"{NOTION_BASE}/blocks/{b['id']}", headers=headers, timeout=10)
                    new_blocks = [
                        {"object": "block", "type": "paragraph",
                         "paragraph": {"rich_text": [{"type": "text", "text": {"content": chunk}}]}}
                        for chunk in [content[i:i+2000] for i in range(0, len(content), 2000)]
                    ]
                    requests.patch(f"{NOTION_BASE}/blocks/{pid}/children", headers=headers, json={"children": new_blocks}, timeout=15)
                return "✅ Page updated."

        except Exception as e:
            logger.error(f"Notion error ({name}): {e}")
            return f"❌ Notion error: {e}"

    # ── query Ollama ──────────────────────────────────────────────────────────
    async def query_ollama(self, messages: List[Dict], tools: bool = True) -> Optional[Dict]:
        try:
            logger.info("Applying dynamic ZCC context compression to chat history...")
            messages = zcc_compress(messages)
        except Exception as ce:
            logger.warning(f"ZCC context compression failed: {ce}")

        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.7, "num_ctx": 16384},
        }
        if tools:
            payload["tools"] = self.tools
        has_images = any("images" in m for m in messages)
        # 2026-07-28: gemma4:31b-cloud's VISION endpoint is flaky -- measured
        # 4/6 HTTP 500 on images while text was 0/6. It is not incapable, just
        # unreliable, so retry before giving up. Without this a single 500
        # surfaced to Owner as "Quota Exceeded".
        _attempts = 4 if has_images else 1
        _last_exc = None
        for _try in range(_attempts):
            try:
                resp = await asyncio.to_thread(self.session.post, OLLAMA_URL, json=payload, timeout=120)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                _last_exc = e
                _status = None
                if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
                    _status = e.response.status_code
                _retryable = (_status is not None and 500 <= _status < 600) or \
                             any(s in str(e) for s in ("500", "502", "503", "504"))
                if has_images and _retryable and _try < _attempts - 1:
                    logger.warning(
                        "vision request failed (%s) — retry %d/%d",
                        _status or "5xx", _try + 1, _attempts - 1)
                    await asyncio.sleep(1.5 * (_try + 1))
                    continue
                break
        e = _last_exc
        if True:
            # Self-healing: if vision keeps failing, fall back to text-only so
            # she still answers instead of erroring out.
            if has_images:
                is_client_error = False
                if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
                    if e.response.status_code in (400, 403, 415) or 500 <= e.response.status_code < 600:
                        is_client_error = True
                elif any(err in str(e) for err in ("400", "403", "415", "500", "502", "503", "504",
                                                    "Bad Request", "Forbidden", "Server Error")):
                    is_client_error = True
                
                if is_client_error:
                    logger.warning("Ollama vision query failed (possibly subscription limits). Self-healing retry without images...")
                    cleaned_messages = []
                    for m in messages:
                        mc = m.copy()
                        mc.pop("images", None)
                        cleaned_messages.append(mc)
                    payload["messages"] = cleaned_messages
                    try:
                        resp = await asyncio.to_thread(self.session.post, OLLAMA_URL, json=payload, timeout=120)
                        resp.raise_for_status()
                        return resp.json()
                    except Exception as re:
                        return {"error": str(re)}
            return {"error": str(e)}

    def is_ollama_quota_or_server_error(self, err_str: str) -> bool:
        if not err_str:
            return False
        err_lower = err_str.lower()
        if "connection refused" in err_lower or "failed to establish a new connection" in err_lower:
            return False
        # 2026-07-28: 5xx removed. Upstream Internal Server Errors are NOT a
        # quota or auth problem -- reporting them as "Quota Exceeded" sent
        # Owner chasing a billing issue that did not exist. Only real
        # auth/quota signals belong here.
        triggers = ["401", "403", "quota", "unauthorized", "token expired",
                    "subscription", "payment required", "429"]
        return any(t in err_lower for t in triggers)

    async def handle_ollama_quota_error(self, event, status_msg=None) -> str:
        """
        Executes ollama signout and signin to generate a fresh sign-in URL,
        then posts it to the chat and returns the message.
        """
        try:
            if status_msg:
                try:
                    await status_msg.edit("⏳ Quota error detected. Resetting Ollama session...")
                except Exception:
                    pass
            
            # 2026-08-08: non-blocking Ollama cloud re-auth.
            # OLD bug: blocking `subprocess.run("ollama signin", ...)` with
            # no timeout froze the whole bot while signin polled ollama.com
            # for the browser auth, and the link arrived (often expired)
            # only after ollama's internal timeout. When the device was
            # still locally "signed in", signin printed "You are already
            # signed in" with NO url -> "Failed to generate".
            # NEW: sign out the stale session, then run signin NON-BLOCKING,
            # grab the connect URL from its early output, send it at once,
            # and leave the signin process detached so it writes the fresh
            # key when Owner authorizes (we must NOT block or kill it --
            # killing it discards the key write, so re-login wouldn't stick).
            _ollama_signout()
            login_url, already_in = _ollama_signin_capture_url()
            # signout didn't clear the local "signed in" state -> force + retry
            if not login_url and already_in:
                _ollama_signout()
                login_url, already_in = _ollama_signin_capture_url()
            if login_url:
                msg = (
                    "⚠️ **Ollama cloud quota/auth expired!**\n\n"
                    "I've logged out the stale session. Re-authorize by "
                    "opening this link in your browser (valid a few minutes):\n"
                    f"👉 {login_url}\n\n"
                    "After you authorize, cloud models work again — retry "
                    "your prompt. The bot stays responsive while you do this. 🚀"
                )
            else:
                extra = " (it still says 'already signed in')" if already_in else ""
                msg = (
                    "⚠️ **Ollama cloud quota/auth expired!**\n\n"
                    f"I logged out but couldn't auto-generate a re-auth link{extra}.\n"
                    "Run this in a terminal to get one:\n"
                    "`/usr/local/bin/ollama signout && /usr/local/bin/ollama signin`"
                )
            
            if status_msg:
                try:
                    await status_msg.edit(msg)
                except Exception:
                    if telethon_client:
                        await event.respond(msg)
            else:
                if telethon_client:
                    await event.respond(msg)
            return msg
        except Exception as e:
            err_msg = f"❌ Failed to reset Ollama session: {e}"
            if status_msg:
                try:
                    await status_msg.edit(err_msg)
                except Exception:
                    if telethon_client:
                        await event.respond(err_msg)
            else:
                if telethon_client:
                    await event.respond(err_msg)
            return err_msg

    async def auto_upload_mentioned_files(self, text: str, chat_id: int):
        import re
        import os
        # Skip auto-uploading if the text represents a directory tree, terminal output, code block, or file listing
        if any(marker in text for marker in ("⚙️", "🐚 Exit", "📂", "📄", "```", "🌳")):
            logger.info("Skipping auto-upload for technical/tool output block to prevent spamming listed files.")
            return
        # Scan for absolute and relative paths
        patterns = [
            r"(?:/home/[a-zA-Z0-9_\-]+|/opt/zara-data|/sdcard|/storage/emulated/0|~)/[a-zA-Z0-9_\-\./]+",
            r"\b[a-zA-Z0-9_\-\./]+\.(?:mp3|wav|mp4|pdf|jpg|jpeg|png|txt|zip|json|bin|tar|gz|aar)\b"
        ]
        found_paths = []
        for pat in patterns:
            found_paths.extend(re.findall(pat, text))
            
        cleaned_paths = []
        for p in found_paths:
            p_clean = p.strip("`*'\"[]() ")
            cleaned_paths.append(p_clean)
            
        for p in set(cleaned_paths):
            candidates = [
                os.path.abspath(os.path.expanduser(p)),
                os.path.abspath(os.path.join(os.path.expanduser("~"), p)),
                os.path.abspath(os.path.join(os.path.expanduser("~"), "zara_uploads", p)),
            ]
            for candidate in candidates:
                if os.path.exists(candidate) and os.path.isfile(candidate):
                    try:
                        logger.info(f"Auto-uploading file found in response text: {candidate}")
                        await telethon_client.send_file(chat_id, candidate, caption=f"Here is your file: {os.path.basename(candidate)}")
                        break
                    except Exception as fe:
                        logger.error(f"Auto-upload failed for {candidate}: {fe}")

    # ── process incoming message ──────────────────────────────────────────────
    async def process_message(self, event, text: str, voice_reply: bool = False, image_path: str = None):
        chat_id    = event.chat_id
        status_msg = None
        is_pinned_status = False
        anim_task  = None

        async def animate_thinking_loop(msg_obj):
            dots = 1
            while True:
                try:
                    await asyncio.sleep(0.8)
                    dots = (dots % 3) + 1
                    await telethon_client.edit_message(event.input_chat, msg_obj.id, f"Thinking{'.' * dots}")
                except asyncio.CancelledError:
                    break
                except Exception as ex:
                    logger.error(f"Error in animate_thinking_loop: {ex}")
                    await asyncio.sleep(0.8)

        async def stop_anim():
            nonlocal anim_task
            if anim_task:
                anim_task.cancel()
                try:
                    await anim_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
                anim_task = None

        try:
            # Try to find the pinned status message in the chat
            try:
                from telethon.tl.functions.users import GetFullUserRequest
                from telethon.tl.functions.messages import GetFullChatRequest
                from telethon.tl.functions.channels import GetFullChannelRequest
                from telethon.tl.types import PeerUser, PeerChat, PeerChannel

                peer = event.message.peer_id
                pinned_msg_id = None

                if isinstance(peer, PeerUser):
                    full = await telethon_client(GetFullUserRequest(event.input_chat))
                    pinned_msg_id = full.full_user.pinned_msg_id
                elif isinstance(peer, PeerChat):
                    full = await telethon_client(GetFullChatRequest(peer.chat_id))
                    pinned_msg_id = full.full_chat.pinned_msg_id
                elif isinstance(peer, PeerChannel):
                    full = await telethon_client(GetFullChannelRequest(event.input_chat))
                    pinned_msg_id = full.full_chat.pinned_msg_id

                if pinned_msg_id:
                    status_msg = await telethon_client.get_messages(event.input_chat, ids=pinned_msg_id)
                    if status_msg:
                        is_pinned_status = True
            except Exception as pe:
                logger.warning(f"Failed to find pinned status message: {pe}")

            if telethon_client:
                try:
                    logger.debug(f"[ReadReceipt] Marking read for chat {chat_id}, msg {event.id}")
                    input_chat = await event.get_input_chat()
                    if input_chat:
                        await telethon_client.send_read_acknowledge(input_chat, max_id=event.id)
                    else:
                        await telethon_client.send_read_acknowledge(event.chat_id, max_id=event.id)
                except Exception as ex:
                    logger.debug(f"[ReadReceipt] Failed to send read acknowledge: {ex}")

            if status_msg:
                try:
                    await status_msg.edit("Thinking.")
                except Exception:
                    status_msg = await event.respond("Thinking.")
                    is_pinned_status = False
            else:
                status_msg = await event.respond("Thinking.")
                is_pinned_status = False

            anim_task = asyncio.create_task(animate_thinking_loop(status_msg))

            messages = [{"role": "system", "content": build_system_prompt(chat_id)}]
            history  = self.memory.get(chat_id)
            messages.extend(history)
            suffix   = self.memory.build_system_suffix(chat_id)
            if suffix:
                messages[0]["content"] += "\n\n" + suffix

            bank_id     = str(chat_id)
            hs_memories = _hindsight.recall(bank_id, text, limit=4)
            if hs_memories:
                messages[0]["content"] += f"\n\n[Long-term memories]\n{hs_memories}"
            hs_models = _hindsight.get_mental_models(bank_id)
            if hs_models:
                messages[0]["content"] += f"\n\n[Learned patterns]\n{hs_models}"

            current_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            user_msg = {"role": "user", "content": f"[{current_ts}] {text}"}
            if image_path:
                try:
                    import base64
                    with open(image_path, "rb") as f:
                        b64_data = base64.b64encode(f.read()).decode("utf-8")
                    user_msg["images"] = [b64_data]
                except Exception as ie:
                    logger.error(f"Failed to load image for Ollama: {ie}")
            messages.append(user_msg)
            self.memory.add(chat_id, "user", text, ts=current_ts)
            self._enqueue_memory_write(chat_id, "user", text, ts_iso=current_ts)

            loop_count = 0
            max_loops = 5
            final = ""
            has_sent_update = False
            all_tool_results = []

            while loop_count < max_loops:
                loop_count += 1
                logger.info(f"--- Starting Autonomous Turn {loop_count}/{max_loops} ---")

                if telethon_client:
                    async with telethon_client.action(event.chat_id, 'typing'):
                        data = await self.query_ollama(messages, tools=True)
                else:
                    data = await self.query_ollama(messages, tools=True)
                
                await stop_anim()

                if not data or "error" in data:
                    err = data.get("error", "AI error") if data else "No response"
                    err_lower = err.lower()
                    if "connection refused" in err_lower or "failed to establish a new connection" in err_lower or "unreachable" in err_lower:
                        try:
                            from utils import log_ollama_downtime
                            log_ollama_downtime("TELEGRAM_MESSAGE", f"Sender: {chat_id} | Msg: {text}")
                        except Exception as le:
                            logger.error(f"Error logging downtime msg: {le}")
                    if self.is_ollama_quota_or_server_error(err):
                        await self.handle_ollama_quota_error(event, status_msg)
                        return
                    if status_msg:
                        try:
                            await status_msg.edit(f"❌ {err}")
                        except Exception:
                            if telethon_client:
                                await event.respond(f"❌ {err}")
                    else:
                        if telethon_client:
                            await event.respond(f"❌ {err}")
                    return

                msg        = data.get("message", {})
                content    = msg.get("content") or ""
                if content:
                    logger.info(f"--- Model Response (Turn {loop_count}) ---\n{content}\n----------------------")
                
                tool_calls = msg.get("tool_calls", []) or []

                if not tool_calls:
                    final = content
                    break

                # Send an intermediate message to the user to let them know she is running tools
                if not has_sent_update and telethon_client:
                    try:
                        has_sent_update = True
                        update_text = f"🔄 I am starting my autonomous execution loop to process your request, boss. Hang on while I run the necessary tools..."
                        if status_msg:
                            await status_msg.delete()
                            status_msg = None
                        status_msg = await event.respond(update_text, reply_to=event.id)
                        is_pinned_status = False
                    except Exception as ue:
                        logger.warning(f"Failed to send intermediate progress update: {ue}")

                # Save assistant's intent with the tool_calls
                messages.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls
                })

                logger.info(f"--- Tool Calls Requested (Turn {loop_count}) ---\n{json.dumps(tool_calls, indent=2)}\n----------------------------")
                
                text_results = []
                for tool in tool_calls:
                    func     = tool.get("function", {})
                    t_name   = func.get("name", "unknown")
                    args_str = func.get("arguments", "{}")
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str
                    except Exception:
                        args = {}

                    logger.info(f"🚀 Running Tool: {t_name} with arguments: {json.dumps(args)}")

                    tool_display = t_name.replace("_", " ").title()
                    if status_msg:
                        try:
                            await status_msg.edit(f"⚙️ Running: **{tool_display}**...")
                        except Exception:
                            pass

                    result = await self.execute_tool(t_name, args, chat_id, event=event)
                    
                    # Log the output
                    result_preview = result[:400] + "..." if len(result) > 400 else result
                    logger.info(f"✅ Tool {t_name} Execution Result (length {len(result)}):\n{result_preview}")

                    # Standard tool role structure back into the messages list
                    messages.append({
                        "role": "tool",
                        "content": result,
                        "name": t_name
                    })

                    if result.startswith("__DOC__:"):
                        _, rest  = result.split("__DOC__:", 1)
                        parts    = rest.split("::", 1)
                        fpath, cap = parts[0], (parts[1] if len(parts) > 1 else "")
                        try:
                            if status_msg:
                                await status_msg.delete()
                                status_msg = None
                            logger.info(f"Uploading document: {fpath} with caption: {cap}")
                            if telethon_client:
                                await telethon_client.send_file(event.chat_id, fpath, caption=cap or None)
                            else:
                                await event.respond(file=fpath, caption=cap or None)
                            logger.info("Document uploaded successfully.")
                        except Exception as de:
                            logger.error(f"❌ Document send failed: {de}", exc_info=True)
                            text_results.append(f"❌ Send doc failed: {de}")

                    elif result.startswith("__REACT__:"):
                        emoji = result.split("__REACT__:", 1)[1].strip()
                        try:
                            if status_msg:
                                await status_msg.delete()
                                status_msg = None
                        except Exception:
                            pass
                        try:
                            await event.react(emoji)
                        except Exception as re_err:
                            logger.warning(f"event.react failed, trying fallback: {re_err}")
                            try:
                                from telethon.tl.functions.messages import SendReactionRequest
                                from telethon.tl.types import ReactionEmoji
                                if telethon_client:
                                    await telethon_client(SendReactionRequest(
                                        peer=event.input_chat,
                                        msg_id=event.id,
                                        reaction=[ReactionEmoji(emoticon=emoji)],
                                    ))
                            except Exception as fe:
                                logger.error(f"Fallback reaction failed: {fe}")

                    elif result.startswith("__REPLY__:"):
                        reply_text = result.split("__REPLY__:", 1)[1].strip()
                        try:
                            if status_msg:
                                await status_msg.delete()
                                status_msg = None
                            await event.reply(reply_text)
                        except Exception:
                            text_results.append(reply_text)

                    elif result.startswith("__STICKER_EMOJI__:"):
                        sticker_emoji = result.split("__STICKER_EMOJI__:", 1)[1].strip()
                        try:
                            await event.respond(sticker_emoji)
                        except Exception:
                            pass

                    elif result.startswith("__STICKER__:"):
                        import base64
                        from telethon.tl.types import InputDocument
                        try:
                            _, doc_id, access_hash, ref_b64, mime = result.split(":", 4)
                            input_doc = InputDocument(
                                id=int(doc_id),
                                access_hash=int(access_hash),
                                file_reference=base64.b64decode(ref_b64),
                            )
                            if status_msg:
                                await status_msg.delete()
                                status_msg = None
                            await event.respond(file=input_doc)
                        except Exception as se:
                            logger.warning(f"Sticker send failed: {se}")

                    else:
                        text_results.append(f"**{t_name}**: {result}")
                        all_tool_results.append(f"⚙️ **{t_name}** Output:\n```\n{result[:1000] + '...' if len(result) > 1000 else result}\n```")

                if status_msg:
                    try:
                        await status_msg.edit(f"Thinking (Autonomous Loop {loop_count+1})...")
                    except Exception:
                        pass

            if all_tool_results:
                # If there are tool outputs, check if the model actually printed details.
                # If the final text is too short, or if the user specifically asked for command outputs
                # (like terminal commands or ls), we append the tool results so nothing is ever lost.
                has_dev_tool = any("Output:" in r or "Exit" in r or "Output" in r for r in all_tool_results)
                if not final or len(final) < 200 or has_dev_tool:
                    formatted_tool_outputs = "\n\n".join(all_tool_results)
                    if final:
                        final = f"{final}\n\n{formatted_tool_outputs}"
                    else:
                        final = formatted_tool_outputs

            if not final:
                final = "✅ All tasks completed successfully, boss."

            final = re.sub(r"^\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]\s*", "", final)
            self.memory.add(chat_id, "assistant", final)
            self._enqueue_memory_write(chat_id, "assistant", final)
            if final:
                raw_for_voice = final
                final = strip_actions(final)
                # Clean up TONE tag from text sent to Telegram
                final = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", final, flags=re.IGNORECASE)
                await self.auto_upload_mentioned_files(final, chat_id)
                
                # Send text response first!
                if is_pinned_status:
                    if len(final) > MAX_MESSAGE_LENGTH:
                        try:
                            await status_msg.edit(final[:MAX_MESSAGE_LENGTH])
                        except Exception:
                            await event.respond(final[:MAX_MESSAGE_LENGTH])
                        for i in range(MAX_MESSAGE_LENGTH, len(final), MAX_MESSAGE_LENGTH):
                            await event.respond(final[i:i+MAX_MESSAGE_LENGTH])
                    else:
                        try:
                            await status_msg.edit(final)
                        except Exception:
                            await event.respond(final)
                else:
                    if len(final) > MAX_MESSAGE_LENGTH:
                        if status_msg:
                            try:
                                await status_msg.delete()
                            except Exception:
                                pass
                            status_msg = None
                        for i in range(0, len(final), MAX_MESSAGE_LENGTH):
                            await event.respond(final[i:i+MAX_MESSAGE_LENGTH])
                    else:
                        if status_msg:
                            try:
                                await status_msg.edit(final)
                            except Exception:
                                await event.respond(final)
                        else:
                            await event.respond(final)
                            
                # Send voice note if active
                if voice_reply:
                    await VoiceHandler.send_voice_reply(event, raw_for_voice)

            else:
                if not content.strip():
                    content = "🤖 Done"
                self.memory.add(chat_id, "user", text, ts=current_ts)
                self._enqueue_memory_write(chat_id, "user", text, ts_iso=current_ts)
                self.memory.add(chat_id, "assistant", content)
                self._enqueue_memory_write(chat_id, "assistant", content)
                _hindsight.retain_from_conversation(str(chat_id), text, content)
                raw_for_voice = content
                content = strip_actions(content)
                # Clean up TONE tag from text sent to Telegram
                content = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", content, flags=re.IGNORECASE)
                await self.auto_upload_mentioned_files(content, chat_id)
                
                if is_pinned_status:
                    if len(content) > MAX_MESSAGE_LENGTH:
                        try:
                            await status_msg.edit(content[:MAX_MESSAGE_LENGTH])
                        except Exception:
                            await event.respond(content[:MAX_MESSAGE_LENGTH])
                        for i in range(MAX_MESSAGE_LENGTH, len(content), MAX_MESSAGE_LENGTH):
                            await event.respond(content[i:i+MAX_MESSAGE_LENGTH])
                    else:
                        try:
                            await status_msg.edit(content)
                        except Exception:
                            await event.respond(content)
                else:
                    if len(content) > MAX_MESSAGE_LENGTH:
                        if status_msg:
                            await status_msg.delete()
                            status_msg = None
                        for i in range(0, len(content), MAX_MESSAGE_LENGTH):
                            await event.respond(content[i:i+MAX_MESSAGE_LENGTH])
                    else:
                        if status_msg:
                            try:
                                await status_msg.edit(content)
                            except Exception:
                                await event.respond(content)
                        else:
                            await event.respond(content)
                            
                # Send voice note if active
                if voice_reply:
                    await VoiceHandler.send_voice_reply(event, raw_for_voice)

        except Exception as e:
            logger.error(f"Process error: {e}", exc_info=True)
            if is_pinned_status:
                try:
                    await status_msg.edit("💤 Idle (ready for prompts)")
                except Exception:
                    pass
                await event.respond(f"❌ Error: {str(e)}")
            else:
                if status_msg:
                    try:
                        await status_msg.edit(f"❌ Error: {str(e)}")
                    except Exception:
                        await event.respond(f"❌ Error: {str(e)}")
                else:
                    await event.respond(f"❌ Error: {str(e)}")
        finally:
            if anim_task:
                anim_task.cancel()

    async def process_text_only(self, chat_id: int, text: str) -> str:
        try:
            messages = [{"role": "system", "content": build_system_prompt(chat_id)}]
            history  = self.memory.get(chat_id)
            messages.extend(history)
            suffix   = self.memory.build_system_suffix(chat_id)
            if suffix:
                messages[0]["content"] += "\n\n" + suffix

            bank_id     = str(chat_id)
            hs_memories = _hindsight.recall(bank_id, text, limit=4)
            if hs_memories:
                messages[0]["content"] += f"\n\n[Long-term memories]\n{hs_memories}"
            hs_models = _hindsight.get_mental_models(bank_id)
            if hs_models:
                messages[0]["content"] += f"\n\n[Learned patterns]\n{hs_models}"

            current_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            messages.append({"role": "user", "content": f"[{current_ts}] {text}"})
            data = await self.query_ollama(messages, tools=True)

            if not data or "error" in data:
                err = data.get("error", "AI error") if data else "No response"
                if self.is_ollama_quota_or_server_error(err):
                    return await self.handle_ollama_quota_error(chat_id)
                return err

            msg        = data.get("message", {})
            content    = msg.get("content") or ""
            content    = re.sub(r"^\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]\s*", "", content)
            tool_calls = msg.get("tool_calls", []) or []

            if tool_calls:
                text_results = []
                for tool in tool_calls:
                    func     = tool.get("function", {})
                    t_name   = func.get("name", "unknown")
                    args_str = func.get("arguments", "{}")
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str
                    except Exception:
                        args = {}

                    result = await self.execute_tool(t_name, args, chat_id)
                    
                    if result.startswith("__DOC__:"):
                        text_results.append(f"📄 Sent Document: {result}")
                    elif result.startswith("__REACT__:"):
                        text_results.append(f"👍 Reacted: {result}")
                    elif result.startswith("__REPLY__:"):
                        text_results.append(result.split("__REPLY__:", 1)[1].strip())
                    elif result.startswith("__STICKER_EMOJI__:"):
                        text_results.append(f"🎨 Sent Sticker: {result}")
                    elif result.startswith("__STICKER__:"):
                        text_results.append(f"🎨 Sent Sticker: {result}")
                    else:
                        text_results.append(f"**{t_name}**: {result}")

                self.memory.add(chat_id, "user", text, ts=current_ts)
                self._enqueue_memory_write(chat_id, "user", text, ts_iso=current_ts)

                if text_results:
                    raw_results    = "\n\n".join(text_results)
                    format_messages = [
                        {
                            "role": "system",
                            "content": (
                                f"You are responding to {chat_user_name(chat_id)}. Tool results are below. "
                                "Present naturally and conversationally. "
                                "Never mention tool names. No markdown formatting except for Telegram mentions (e.g. @username or [Name](tg://user?id=12345) which are encouraged)."
                            ),
                        },
                        {"role": "user", "content": text},
                        {"role": "assistant", "content": f"[Tool results]\n{raw_results}"},
                        {"role": "user", "content": "Now present this to me naturally."},
                    ]
                    fmt_data = await self.query_ollama(format_messages, tools=False)
                    if fmt_data and "error" not in fmt_data:
                        formatted = fmt_data.get("message", {}).get("content", "").strip()
                        formatted = re.sub(r"\*\*(.+?)\*\*", r"\1", formatted)
                        formatted = re.sub(r"\*(.+?)\*",    r"\1", formatted)
                        formatted = re.sub(r"#{1,6}\s*",    "",    formatted)
                        final     = formatted or raw_results
                    else:
                        if fmt_data and "error" in fmt_data and self.is_ollama_quota_or_server_error(fmt_data["error"]):
                            return await self.handle_ollama_quota_error(chat_id)
                        final = raw_results
                else:
                    final = content.strip() or "✅ Done"

                final = re.sub(r"^\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]\s*", "", final)
                self.memory.add(chat_id, "assistant", final)
                self._enqueue_memory_write(chat_id, "assistant", final)
                return final
            else:
                if not content.strip():
                    content = "🤖 Done"
                self.memory.add(chat_id, "user", text, ts=current_ts)
                self._enqueue_memory_write(chat_id, "user", text, ts_iso=current_ts)
                content = re.sub(r"^\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]\s*", "", content)
                self.memory.add(chat_id, "assistant", content)
                self._enqueue_memory_write(chat_id, "assistant", content)
                _hindsight.retain_from_conversation(str(chat_id), text, content)
                return content
        except Exception as e:
            logger.error(f"process_text_only error: {e}", exc_info=True)
            return f"❌ Error: {str(e)}"


