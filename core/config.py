"""
config.py — All configuration constants and environment variables
"""
import os
import json
from pathlib import Path

# ── Telegram ─────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN     = os.environ.get("AGENT_TOKEN", "")
ALLOWED_CHAT_IDS   = json.loads(os.environ.get("ALLOWED_CHAT_IDS", "[123456789,123456780,123456781]"))
# Group chats: when enabled, the v2 gateway replies in group chats but
# ONLY when Zara is @mentioned or her message is replied to (so she's not
# spammy). ALLOWED_GROUP_IDS empty = any group the account is in; set a
# JSON list of negative chat ids to restrict to specific groups.
GROUP_CHATS_ENABLED = os.environ.get("ZARA_GROUP_CHATS", "1") == "1"
ALLOWED_GROUP_IDS   = json.loads(os.environ.get("ALLOWED_GROUP_IDS", "[]"))

# ── Telethon (user account) ───────────────────────────────────────────────────
TELETHON_API_ID    = int(os.environ.get("TELETHON_API_ID", "12345678"))
TELETHON_API_HASH  = os.environ.get("TELETHON_API_HASH", "")
TELETHON_SESSION   = os.environ.get("TELETHON_SESSION", "")
BRUNO_USERNAME     = os.environ.get("BRUNO_USERNAME", "@BrunoBeagleBot")
BRUNO_BOT_ID       = 123456782
GROUP_ID           = int(os.environ.get("GROUP_ID", "-1001234567890"))
# MTProto proxy for telethon — lets the bot reach Telegram even when the
# ISP blocks it (e.g. the India ban) WITHOUT depending on a phone-wide VPN
# (which leaks Termux/IPv6 traffic around the tunnel). OFF by default ("").
# Format: "server:port:secret" (get one from @MTProxybot or a public list).
# When set, main_v2 dials Telegram through it via the MTProxy connection class.
ZARA_MTPROXY       = os.environ.get("ZARA_MTPROXY", "")

# ── Ubuntu daemon ─────────────────────────────────────────────────────────────
UBUNTU_PORT        = int(os.environ.get("UBUNTU_PORT", "8081"))
UBUNTU_SECRET      = os.environ.get("WEBHOOK_SECRET", "change-me")
# Optional second person: addressed by GUEST_NAME when writing from GUEST_CHAT_ID
# (the id must also be in ALLOWED_CHAT_IDS). Empty id = everyone is "Owner".
GUEST_CHAT_ID      = os.environ.get("GUEST_CHAT_ID", "").strip()
GUEST_NAME         = os.environ.get("GUEST_NAME", "").strip() or "Sam"


def chat_user_name(chat_id) -> str:
    """Name the prompts use for whoever is writing from ``chat_id``."""
    if GUEST_CHAT_ID and str(chat_id) == GUEST_CHAT_ID:
        return GUEST_NAME.lower()
    return "Owner"


DATA_DIR           = os.environ.get("AGENT_DATA_DIR", "/data/data/com.termux/files/home/.agent_data")
MEMORY_DIR         = os.environ.get("AGENT_MEMORY_DIR", "/data/data/com.termux/files/home/zara_memory")
# Per-agent sandboxes: each sub-agent gets agent_workspaces/<agent>/ with
# results/ (auto-saved run output) + files/ (scratch). Under the project
# dir so the coder's ~/files-locked run_command can reach it. Gitignored.
# (core.agent_workspace is the source of truth and reads the same env var;
# default is derived repo-relative so it's correct on any machine.)
AGENT_WORKSPACE_ROOT = os.environ.get(
    "AGENT_WORKSPACE_ROOT",
    str(Path(__file__).resolve().parent.parent / "agent_workspaces"))
# "Agent Skills": folder-based SKILL.md instruction
# packets loaded into the registry at startup. Repo-relative so it's
# correct on any machine; gitignored content can be dropped in too.
AGENT_SKILLS_DIR = os.environ.get(
    "AGENT_SKILLS_DIR",
    str(Path(__file__).resolve().parent.parent / "agent_skills"))
UBUNTU_IP_FILE     = Path(DATA_DIR) / "ubuntu_ip.txt"

try:
    _ubuntu_ip: str | None = UBUNTU_IP_FILE.read_text().strip() or None
except Exception:
    _ubuntu_ip: str | None = None

# ── Hindsight memory ──────────────────────────────────────────────────────────
HINDSIGHT_PORT     = int(os.environ.get("HINDSIGHT_PORT", "8888"))
HINDSIGHT_BANK     = os.environ.get("HINDSIGHT_BANK", "owner")

# ── Zara PWA ──────────────────────────────────────────────────────────────────
ZARA_PORT          = int(os.environ.get("ZARA_PORT", "8090"))
ZARA_URL           = f"http://localhost:{ZARA_PORT}"

# ── Download links ────────────────────────────────────────────────────────────
# Public base URL of the cloudflared tunnel that fronts the PWA. Used to build
# tappable file-download links (share_file skill + /dl/<token> endpoint) so a
# file an agent produces reaches Owner's phone over the tunnel — works even
# when Telegram is blocked, and in the PWA where send_file can't deliver.
PUBLIC_BASE_URL    = os.environ.get("ZARA_PUBLIC_URL", "https://example.com").rstrip("/")
# How long a generated download link stays valid (hours).
DOWNLOAD_LINK_TTL_H = int(os.environ.get("ZARA_DL_TTL_H", "48"))

# ── Discord (multi-bot: one Application/bot per agent) ────────────────────────
# Each agent runs as its OWN Discord bot (own name + avatar), all in one
# process sharing one Gateway + the ~/.memory brain. Tokens come ONLY from
# the environment (~/.agent_env) — never hard-coded. Create one Application
# per agent at discord.com/developers, add a Bot, enable the MESSAGE CONTENT
# intent, paste each token below, invite all bots to one private server.
DISCORD_TOKENS = {
    "zara": os.environ.get("DISCORD_TOKEN_ZARA", ""),   # orchestrator (full gateway)
    "rhea": os.environ.get("DISCORD_TOKEN_RHEA", ""),   # coder
    "sia":  os.environ.get("DISCORD_TOKEN_SIA",  ""),   # reasoner
    "zoya": os.environ.get("DISCORD_TOKEN_ZOYA", ""),   # researcher
    "nova": os.environ.get("DISCORD_TOKEN_NOVA", ""),   # ml_intern
    "myra": os.environ.get("DISCORD_TOKEN_MYRA", ""),   # recruiter
}
# Pet name → canonical sub-agent name (zara = orchestrator, no sub-agent).
DISCORD_AGENT_MAP = {
    "rhea": "coder", "sia": "reasoner", "zoya": "researcher",
    "nova": "ml_intern", "myra": "recruiter",
}
# Only this Discord user id is answered (your own). Empty = answer any human
# (fine only if the bots live in a private, invite-only server).
DISCORD_OWNER_ID = os.environ.get("DISCORD_OWNER_ID", "")
# Topic channel → which agent "owns" it (responds there WITHOUT an @mention).
# "zara" = the orchestrator. Matched case-insensitively, '#' stripped, and by
# prefix (so 'coding-help' → coder). Channels not listed need an @mention.
DISCORD_CHANNEL_OWNERS = {
    # Zara (chat, language, projects, life-admin)
    "general": "zara", "chat": "zara", "zara": "zara", "zara-hq": "zara",
    "welcome": "zara", "about": "zara", "intro": "zara", "help": "zara",
    "zara-craft": "zara", "zaracraft": "zara", "game": "zara",
    "german": "zara", "deutsch": "zara", "projects": "zara", "project": "zara",
    "reminders": "zara", "email": "zara", "inbox": "zara",
    "docs": "zara", "documents": "zara", "portfolio": "zara", "memory": "zara",
    "voice": "zara", "vision": "zara", "status": "zara",
    # specialists
    # Rhea — coder
    "coding": "coder", "code": "coder", "code-review": "coder",
    "debugging": "coder", "debug": "coder", "dev": "coder", "rhea": "coder",
    "self-evolution-codes": "coder", "self-evolution": "coder",
    # Nova — ml_intern
    "ai-ml-news": "ml_intern", "ml-news": "ml_intern", "ai-news": "ml_intern",
    "papers": "ml_intern", "ml": "ml_intern", "nova": "ml_intern",
    # Zoya — researcher
    "research": "researcher", "deep-dives": "researcher", "deep": "researcher",
    "zoya": "researcher",
    # Sia — reasoner
    "strategy": "reasoner", "thinking": "reasoner", "decisions": "reasoner",
    "planning": "reasoner", "sia": "reasoner",
    # Myra — recruiter
    "hiring": "recruiter", "resumes": "recruiter", "candidates": "recruiter",
    "recruiting": "recruiter", "myra": "recruiter",
}
# Stable session/memory key so Discord shares ONE continuous Zara with the
# Telegram bot + PWA (they all rehydrate from the same ~/.memory store).
DISCORD_CHAT_ID = int(os.environ.get("DISCORD_CHAT_ID", str(ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456789)))

# ── Calendar (Google Calendar private iCal URL — no OAuth) ────────────────────
# Get it from Google Calendar → Settings → "Settings for my calendars" →
# (your calendar) → "Integrate calendar" → "Secret address in iCal format".
# The morning briefing fetches + parses today's events from it. Empty = skip.
CAL_ICAL_URL = os.environ.get("CAL_ICAL_URL", "")

# ── Notion ────────────────────────────────────────────────────────────────────
NOTION_TOKEN       = os.environ.get("NOTION_TOKEN", "")
NOTION_VERSION     = "2022-06-28"
NOTION_BASE        = "https://api.notion.com/v1"

# ── Webhook ───────────────────────────────────────────────────────────────────
WEBHOOK_SECRET     = os.environ.get("WEBHOOK_SECRET", "change-me")
WEBHOOK_PORT       = int(os.environ.get("WEBHOOK_PORT", "8080"))

# ── Email (Gmail SMTP) ────────────────────────────────────────────────────────
GMAIL_USER         = os.environ.get("GMAIL_EMAIL", "owner@mail.test")
GMAIL_PASSWORD     = os.environ.get("GMAIL_APP_PASSWORD", "")
SUMMARY_TO_EMAIL   = os.environ.get("SUMMARY_EMAIL", "")

# ── LangGraph rebuild (default ON, coexisting) ──────────────────────────────
# 1 = route turns through the new daren engine (default, Phase 5 cutover).
# 0 = use the existing gateway.AgentLoop (kept as the hard escape hatch).
# Shadow mode (ZARA_LANGGRAPH_SHADOW=1) runs BOTH and logs diffs without
# changing the default path — useful when investigating parity regressions.
# Set ZARA_LANGGRAPH_PRIMARY=0 to fall back to the legacy loop for a turn /
# session without rebuilding.
ZARA_LANGGRAPH_PRIMARY = os.environ.get("ZARA_LANGGRAPH_PRIMARY", "1") == "1"
ZARA_LANGGRAPH_SHADOW  = os.environ.get("ZARA_LANGGRAPH_SHADOW",  "0") == "1"

# ── Ollama / Models ───────────────────────────────────────────────────────────
OLLAMA_URL          = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_GENERATE_URL = os.environ.get("OLLAMA_GENERATE_URL", "http://localhost:11434/api/generate")
# 2026-08-30: this default used to be "gemma4:31b-cloud" — a July orchestrator
# replaced twice since. The stale name was not the real problem; the SILENCE
# was. A service started without .agent_env resolved MODEL to gemma4 and every
# downstream report then named it with full confidence, which is where Zara's
# false "I'm running on gemma4:31b-cloud" claim came from. MODEL_FROM_ENV makes
# the fallback visible so zara_healthcheck can flag a default as a default
# instead of reporting a guess as fact.
MODEL_FROM_ENV      = bool(os.environ.get("OLLAMA_MODEL"))
MODEL               = os.environ.get("OLLAMA_MODEL") or "nvidia/nemotron-3-super-120b-a12b"
# Strong cloud model for self-evolution / skill codegen (Rhea writing tools for
# Zara). glm-5.2:cloud verified reachable; falls back via env if it degrades.
EVOLUTION_MODEL     = os.environ.get("EVOLUTION_MODEL", "glm-5.2:cloud")
# Vision model for photo/video frame analysis. qwen3-vl:235b-cloud is a
# strong VLM (verified: reads detail gemma misses) — describe_image falls
# back to MODEL if it errors. VISION_FRAMES = frames sampled per clip.
# qwen3-vl:235b-instruct was RETIRED 2026-06-16 (HTTP 410). gemma4:31b-cloud
# (also the main MODEL) is multimodal and verified on real photos.
VISION_MODEL        = os.environ.get("VISION_MODEL", "gemma4:31b-cloud")
# 2026-10-03: dedicated emitter for strict JSON-only jobs (nightly memory
# consolidation). Must be a NON-REASONING model: on a reasoning model the
# budget is spent inside the reasoning trace and `content` returns EMPTY, so
# fact extraction silently produced 0 facts every night. gemma is the
# designated emit-JSON-only emitter elsewhere in this codebase for the same
# reason. Falls back to MODEL if unset.
CONSOLIDATION_MODEL = os.environ.get("CONSOLIDATION_MODEL", "gemma4:31b-cloud")
# Hours of silence from Owner after which his next message starts a new session
# (memory_layer/sessions.py). 0 turns sessions off.
ZARA_SESSION_GAP_HOURS = float(os.environ.get("ZARA_SESSION_GAP_HOURS", "4"))
VISION_FRAMES       = int(os.environ.get("VISION_FRAMES", "5"))
# Coding sub-agent model. Zara (MODEL) orchestrates; the coder does the
# heavy lifting on a stronger code model. Cloud tag = zero phone-RAM cost.
# NOTE: qwen3-coder:480b-cloud was the first pick but its Ollama *cloud*
# tag returns 500 on real agentic payloads (overloaded "High Usage" tag).
# qwen3-coder:480b — strongest coder available (480B, coding-tuned) AND
# qwen3-coder:480b-cloud is BACK to HARD-500ing on our prompt (re-verified
# 2026-06-12 by bisecting the live payload): its Ollama-cloud chat template
# parses the literal <tool_call>/<tool_response> tags we embed in the system
# prompt (Hermes text protocol) and 500s on them — neutralising just those
# tags makes the identical payload 200 again. The "re-pull fixed it" note
# was wrong/transient. minimax-m2, glm-4.6 and kimi-k2.5 ALL tolerate the
# tags (2/2 on the raw payload); kimi-k2.5 verified end-to-end through the
# real coder loop (plans, writes the file, runs it, asserts, honest success).
# Fallbacks if it degrades: glm-4.6:cloud, minimax-m2:cloud.
# 2026-07-30: glm-5.2 -> kimi-k2.6. glm was benchmarked at 0/5 on
# HERMES-style tool calls (the format the gateway actually uses --
# tools in the system prompt, calls as <tool_call> text). It emits
# broken shapes: args flattened to top level ({"name": "run_shell",
# "cmd": "..."}) and name/args split across lines. It scores 5/5 only
# on the OpenAI `tools` API field, which this codebase never uses.
# kimi-k2.6 and kimi-k2.5 are 5/5, gpt-oss:120b 4/5; k2.5 retires
# 2026-07-31 so k2.6 is the pick.
# (superseded) 2026-07-29: kimi-k2.5 retires 2026-07-31. glm-5.2:cloud verified live
# (chat 1.5s, tool call returns correct name + args).
CODING_MODEL        = os.environ.get("CODING_MODEL", "kimi-k2.6:cloud")
# Hand-to-frontier bridge: when the free coder (Rhea) genuinely hits her
# ceiling (empty reply on a big task / round cap / partial with errors),
# append a paste-ready handoff block so Owner can give the task to a
# frontier coding agent instead of faking or stalling. "0" to disable.
CODER_HANDOFF_BRIDGE = os.environ.get("ZARA_CODER_HANDOFF", "1") == "1"
# Row 5 honest self-repair: when the coder hits a genuine ceiling (empty
# reply on a big task / round cap / partial-with-errors), spend one reframe
# turn ("do only the smallest first step, verify it") in the same session
# before the human handoff fires. Same capable model, no fabricating fallback,
# bounded to one pass. "0" to disable.
CODER_SELF_REPAIR = os.environ.get("ZARA_CODER_SELF_REPAIR", "1") == "1"

# Row 3 multi-step orchestration: teach the orchestrator a planning procedure
# -- a numbered plan + step-tick for work it handles itself, and DECOMPOSITION
# into dependent run_agent tasks (using the `after` field) for heavy work
# instead of one monolithic handoff. The 8-round orchestrator cap is
# INTENTIONAL (8->20 was tried+rejected 2026-08-05 -- a slower failure); this
# adds structure, not rounds. Prompt-only, no loop change. "0" to disable.
ORCH_PLANNING = os.environ.get("ZARA_ORCH_PLANNING", "1") == "1"
# Reasoning sub-agent model — for hard non-coding analysis/planning that
# Zara delegates. Cloud tag = zero phone-RAM cost.
# SWITCHED 2026-06-12 glm-5.1 → minimax-m2: benchmarked, glm-5.1 returned
# EMPTY content on every medium/large payload (3+ runs) — the reasoner was
# silently failing. minimax-m2 is reliable (3/3) and a strong MoE reasoner.
# SWITCHED 2026-06-13 minimax-m2 → kimi-k2.5: minimax-m2 hard-500s on the
# REAL agent-loop payload (full skill-list system prompt) — reproduced
# deterministically with tests/_diag_agents2.py; both reasoner and recruiter
# died "[partial] having trouble thinking" every run on 06-12 night. The
# synthetic-payload benchmark passed, the live payload didn't. glm-4.6 still
# returns EMPTY. kimi-k2.5 succeeds end-to-end on the same diag (and already
# powers the coder reliably). Fallback if it degrades: minimax-m2 for
# NON-tool reasoning only.
# 2026-07-29: kimi-k2.5 retires 2026-07-31. gpt-oss:120b-cloud is what
# .agent_env already exports and what produced Sia/Myra output today.
REASONING_MODEL     = os.environ.get("REASONING_MODEL", "nvidia/nemotron-3-super-120b-a12b")
# Verified-live fallback ladder (2026-08-31 11:00 probes: kimi-k2.6:cloud
# 12s, glm-5.2:cloud 4s, gpt-oss:120b-cloud 1s) for callers whose PRIMARY
# model hangs or 500s. deep_research synthesis and the cloud-auth health
# check share it: one sick model is not a cloud outage.
RESEARCH_FALLBACK_MODELS = os.environ.get(
    "RESEARCH_FALLBACK_MODELS", "kimi-k2.6:cloud,glm-5.2:cloud,gpt-oss:120b-cloud")


def fallback_model_chain(requested: str) -> list:
    """[requested] + the RESEARCH_FALLBACK_MODELS ladder, deduped, order
    preserved. Used by deep_research's LLM and the auth health check."""
    chain = []
    for m in [requested, *(RESEARCH_FALLBACK_MODELS or "").split(",")]:
        m = (m or "").strip()
        if m and m not in chain:
            chain.append(m)
    return chain

# ── Portfolio analytics channel ───────────────────────────────────────────────
# The portfolio site posts a message per visit + per contact-form inquiry to
# this private channel. Zara captures them SILENTLY (no ping) and builds
# analytics. Set the channel id in the env; unset or "" disables capture.
PORTFOLIO_CHANNEL_ID = int(os.environ.get("PORTFOLIO_CHANNEL_ID", "") or 0)

# ── Autonomy (self-directed agency loop) ──────────────────────────────────────
# When ZARA_AUTONOMY=1, the autonomy cron job lets Zara reflect on her own
# state during quiet moments and CHOOSE her own action (message Owner, run a
# sub-agent, light maintenance, update her intentions) — or stay idle. OFF by
# default so it can be watched before being trusted. Bounded by a cooldown so
# she acts at most once every ZARA_AUTONOMY_COOLDOWN_H hours, waking hours only.
ZARA_AUTONOMY           = os.environ.get("ZARA_AUTONOMY", "0")  # "1" to enable
ZARA_AUTONOMY_COOLDOWN_H = os.environ.get("ZARA_AUTONOMY_COOLDOWN_H", "3")

# ── Telemetry bot (ops alerts routed OFF the main Zara chat) ──────────────────
# The 🩺 self-healing / telemetry reports are sent via a SEPARATE Telegram
# bot to a dedicated ops channel, so they don't clutter Zara's persona chat.
# Both MUST come from the environment (~/.agent_env) — never hard-coded:
#   TELEMETRY_BOT_TOKEN  — the bot's API token (rotate via BotFather if leaked)
#   TELEMETRY_CHAT_ID    — the ops channel/group chat id (add the bot to it)
# If either is unset, the telemetry send is skipped (logged), not crashed.
TELEMETRY_BOT_TOKEN = os.environ.get("TELEMETRY_BOT_TOKEN", "")
TELEMETRY_CHAT_ID   = os.environ.get("TELEMETRY_CHAT_ID", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
LOCK_FILE          = os.environ.get("LOCK_FILE", "/data/data/com.termux/files/usr/tmp/agent.lock")
# Android keeps the evolver on shared storage; elsewhere it lives with the data.
_EVOLVER_DIR = "/sdcard/evolver" if os.path.isdir("/sdcard") else os.path.join(DATA_DIR, "evolver")
GENE_POOL_PATH     = os.environ.get("GENE_POOL_PATH", os.path.join(_EVOLVER_DIR, "gene_pool.db"))
EVOLUTION_LOG      = os.environ.get("EVOLUTION_LOG", os.path.join(_EVOLVER_DIR, "evolution.log"))
SCREENSHOT_DIR     = Path("/sdcard/DCIM/Screenshots")
CONVERSATION_FILE  = Path(DATA_DIR) / "conversations.json"

# ── Limits ────────────────────────────────────────────────────────────────────
MAX_MESSAGE_LENGTH = 4096
MAX_OUTPUT_LENGTH  = 3000
SANDBOX_TIMEOUT    = 10

# ── Web pipeline ──────────────────────────────────────────────────────────────
WEB_FETCH_MAX_BYTES  = 10 * 1024 * 1024
WEB_FETCH_MAX_CHARS  = 100_000
WEB_CACHE_TTL        = 900
# Was qwen2.5:0.5b — NEVER installed on the phone, so every web_fetch
# summary errored out ('model not found') then fell back to a slow MODEL
# call. Default to MODEL (gemma4:31b-cloud, installed + capable) instead.
WEB_SUMMARIZE_MODEL  = os.environ.get("WEB_SUMMARIZE_MODEL", MODEL)
WEB_PREAPPROVED = {
    "docs.python.org", "developer.mozilla.org", "doc.rust-lang.org",
    "react.dev", "nextjs.org", "vuejs.org", "pytorch.org", "tensorflow.org",
    "fastapi.tiangolo.com", "pandas.pydata.org", "numpy.org",
    "platform.openai.com", "github.com",
    "stackoverflow.com", "arxiv.org", "wikipedia.org",
}

# ── Proactive messaging ───────────────────────────────────────────────────────
PROACTIVE_ENABLED   = os.environ.get("PROACTIVE_ENABLED", "1") == "1"

# Persist the on/off choice so it SURVIVES RESTARTS. Without this, turning
# proactive off only flipped an in-memory flag — the next restart reset it
# to the env default (on), so it came back was real.
# set_proactive_enabled() writes the file + updates the live flag; the
# persisted value is loaded here at import so every startup honours the
# last choice.
_PROACTIVE_STATE_FILE = Path(DATA_DIR) / "proactive_enabled"


def set_proactive_enabled(on: bool) -> None:
    """Flip proactive messaging on/off AND persist it across restarts."""
    global PROACTIVE_ENABLED
    PROACTIVE_ENABLED = bool(on)
    try:
        _PROACTIVE_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _PROACTIVE_STATE_FILE.write_text("1" if on else "0", encoding="utf-8")
    except Exception:
        pass


try:
    if _PROACTIVE_STATE_FILE.exists():
        PROACTIVE_ENABLED = _PROACTIVE_STATE_FILE.read_text(encoding="utf-8").strip() == "1"
except Exception:
    pass
PROACTIVE_MIN_HOURS = float(os.environ.get("PROACTIVE_MIN_HOURS", "2"))
PROACTIVE_MAX_HOURS = float(os.environ.get("PROACTIVE_MAX_HOURS", "8"))

# ── Voice ─────────────────────────────────────────────────────────────────────
VOICE_ENABLED    = os.environ.get("VOICE_ENABLED", "1") == "1"
VOICE_REPLY      = os.environ.get("VOICE_REPLY", "0") == "1"
VOSK_MODEL_PATH  = os.environ.get("VOSK_MODEL_PATH", "/data/data/com.termux/files/home/vosk-model")
# Optional Hindi STT model. When present, incoming voice notes are
# transcribed with BOTH models and the better (more words) result wins —
# so Hindi, English, and Hinglish all "just work" without a language flag.
VOSK_MODEL_PATH_HI = os.environ.get("VOSK_MODEL_PATH_HI", "/data/data/com.termux/files/home/vosk-model-hi")
VOICE_DIR        = Path(os.environ.get("VOICE_DIR", f"{DATA_DIR}/voice"))
# TTS voice (edge-tts). Aria is a warm, natural conversational US voice.
# Other nice options: en-US-JennyNeural, en-GB-SoniaNeural, en-IE-EmilyNeural.
# Rate/pitch default to neutral (the old -12%/-4Hz sounded sluggish).
# FRIDAY-style: en-IE-EmilyNeural (Irish English female). English-only — she
# understands Hindi but always replies/speaks in English.
VOICE_NAME       = os.environ.get("VOICE_NAME", "hi-IN-SwaraNeural")
VOICE_NAME_EN    = os.environ.get("VOICE_NAME_EN", "en-IE-EmilyNeural")
VOICE_RATE       = os.environ.get("VOICE_RATE", "+0%")
VOICE_PITCH      = os.environ.get("VOICE_PITCH", "+0Hz")

# ── Sticker packs ─────────────────────────────────────────────────────────────
PYTHONHUB_CHANNEL   = "PythonHub"
STICKER_PACK_NORMAL = "agent_stickers_normal"

# ── Bootstrap memory ──────────────────────────────────────────────────────────
BOOTSTRAP_BUDGET = int(os.environ.get("BOOTSTRAP_BUDGET_CHARS", "4000"))

# ── German tutor ──────────────────────────────────────────────────────────────
GERMAN_TIP_HOUR = int(os.environ.get("GERMAN_TIP_HOUR", "9"))


# ── Needle local router ───────────────────────────────────────────────────────
# When enabled, registers the `needle_route` skill — a 26M-param local
# function-calling model that picks the right tool for a query in ~50-200ms.
# gemma is the meta-router; she invokes needle when she wants a fast
# classification over a fixed skill set. Off by default until 8 fine-tuned
# category checkpoints are in place.
NEEDLE_ROUTER_ENABLED = os.environ.get("ZARA_NEEDLE_ROUTER", "0") == "1"
NEEDLE_ROUTER_PATH = os.environ.get(
    "ZARA_NEEDLE_PATH", "/home/user/needle"
)
NEEDLE_CONFIDENCE_THRESHOLD = float(
    os.environ.get("ZARA_NEEDLE_CONFIDENCE", "0.40")
)

# ── TencentDB-Agent-Memory bridge (read-only knowledge surfaces: LLM-Wiki + Code-Graph) ──
# Off by default. To enable: set ZARA_TENCENTDB_MEMORY=1 + bring up the upstream
# Knowledge Service (docker stack in /home/user/projects/tencentdb-agent-memory).
# See tools/tencentdb_memory.py for the bridge contract.
ZARA_TENCENTDB_MEMORY    = os.environ.get("ZARA_TENCENTDB_MEMORY", "0") == "1"
TENCENTDB_KNOWLEDGE_URL  = os.environ.get("TENCENTDB_KNOWLEDGE_URL",
                                          "http://localhost:8421/v3").rstrip("/")
TENCENTDB_SERVICE_ID     = os.environ.get("TENCENTDB_SERVICE_ID", "zara").strip()
TENCENTDB_TIMEOUT        = float(os.environ.get("TENCENTDB_TIMEOUT", "15"))

# ── TrendShift.io tracker (live trending GitHub repos by momentum) ──
# Off by default. When ZARA_TRENDSHIFT=1 the trendshift_trending skill becomes
# active and the site_monitor cron probes trendshift.io alongside the other
# content sites. Zero deps — stdlib urllib only. See tools/trendshift.py.
ZARA_TRENDSHIFT    = os.environ.get("ZARA_TRENDSHIFT", "0") == "1"
TRENDSHIFT_URL     = os.environ.get("TRENDSHIFT_URL",
                                    "https://trendshift.io").rstrip("/")
TRENDSHIFT_TIMEOUT = float(os.environ.get("TRENDSHIFT_TIMEOUT", "15"))

# ── Ensure dirs exist ─────────────────────────────────────────────────────────
EVOLVER_DIR = os.environ.get("EVOLVER_DIR", os.path.join(DATA_DIR, "evolver"))
os.makedirs(EVOLVER_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
