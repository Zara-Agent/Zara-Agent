"""
config.py — All configuration constants and environment variables
"""
import os
import json
from pathlib import Path

# ── Telegram ─────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN     = os.environ.get("AGENT_TOKEN", "")
ALLOWED_CHAT_IDS   = json.loads(os.environ.get("ALLOWED_CHAT_IDS", "[123456789,123456780,123456781]"))

# ── Telethon (user account) ───────────────────────────────────────────────────
TELETHON_API_ID    = int(os.environ.get("TELETHON_API_ID", "12345678"))
TELETHON_API_HASH  = os.environ.get("TELETHON_API_HASH", "")
TELETHON_SESSION   = os.environ.get("TELETHON_SESSION", "")
BRUNO_USERNAME     = os.environ.get("BRUNO_USERNAME", "@BrunoBeagleBot")
BRUNO_BOT_ID       = 123456782
GROUP_ID           = int(os.environ.get("GROUP_ID", "-1001234567890"))

# ── Ubuntu daemon ─────────────────────────────────────────────────────────────
UBUNTU_PORT        = int(os.environ.get("UBUNTU_PORT", "8081"))
UBUNTU_SECRET      = os.environ.get("WEBHOOK_SECRET", "change-me")
DATA_DIR           = os.environ.get("AGENT_DATA_DIR", "/data/data/com.termux/files/home/.agent_data")
MEMORY_DIR         = os.environ.get("AGENT_MEMORY_DIR", "/data/data/com.termux/files/home/zara_memory")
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

# ── Ollama / Models ───────────────────────────────────────────────────────────
OLLAMA_URL          = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_GENERATE_URL = os.environ.get("OLLAMA_GENERATE_URL", "http://localhost:11434/api/generate")
MODEL               = os.environ.get("OLLAMA_MODEL", "gemma4:31b-cloud")
EVOLUTION_MODEL     = os.environ.get("EVOLUTION_MODEL", "glm-5.1:cloud")

# ── Paths ─────────────────────────────────────────────────────────────────────
LOCK_FILE          = os.environ.get("LOCK_FILE", "/data/data/com.termux/files/usr/tmp/agent.lock")
GENE_POOL_PATH     = os.environ.get("GENE_POOL_PATH", "/sdcard/evolver/gene_pool.db")
EVOLUTION_LOG      = os.environ.get("EVOLUTION_LOG", "/sdcard/evolver/evolution.log")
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
WEB_SUMMARIZE_MODEL  = os.environ.get("WEB_SUMMARIZE_MODEL", "qwen2.5:0.5b")
WEB_PREAPPROVED = {
    "docs.python.org", "developer.mozilla.org", "doc.rust-lang.org",
    "react.dev", "nextjs.org", "vuejs.org", "pytorch.org", "tensorflow.org",
    "fastapi.tiangolo.com", "pandas.pydata.org", "numpy.org",
    "docs.anthropic.com", "platform.openai.com", "github.com",
    "stackoverflow.com", "arxiv.org", "wikipedia.org",
}

# ── Proactive messaging ───────────────────────────────────────────────────────
PROACTIVE_ENABLED   = os.environ.get("PROACTIVE_ENABLED", "1") == "1"
PROACTIVE_MIN_HOURS = float(os.environ.get("PROACTIVE_MIN_HOURS", "2"))
PROACTIVE_MAX_HOURS = float(os.environ.get("PROACTIVE_MAX_HOURS", "8"))

# ── Voice ─────────────────────────────────────────────────────────────────────
VOICE_ENABLED    = os.environ.get("VOICE_ENABLED", "1") == "1"
VOICE_REPLY      = os.environ.get("VOICE_REPLY", "0") == "1"
VOSK_MODEL_PATH  = os.environ.get("VOSK_MODEL_PATH", "/data/data/com.termux/files/home/vosk-model")
VOICE_DIR        = Path(os.environ.get("VOICE_DIR", f"{DATA_DIR}/voice"))

# ── Sticker packs ─────────────────────────────────────────────────────────────
PYTHONHUB_CHANNEL   = "PythonHub"
STICKER_PACK_NORMAL = "agent_stickers_normal"
STICKER_PACKS_FLIRTY = []

# ── Bootstrap memory ──────────────────────────────────────────────────────────
BOOTSTRAP_BUDGET = int(os.environ.get("BOOTSTRAP_BUDGET_CHARS", "4000"))

# ── German tutor ──────────────────────────────────────────────────────────────
GERMAN_TIP_HOUR = int(os.environ.get("GERMAN_TIP_HOUR", "9"))

# ── Ensure dirs exist ─────────────────────────────────────────────────────────
os.makedirs("/sdcard/evolver", exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
