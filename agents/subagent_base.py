import logging
import os
import requests
import asyncio
import tempfile
import time as _time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Global registry of sub-agents
_AGENT_REGISTRY: Dict[str, 'BaseSubAgent'] = {}

# Injectable Telethon client to send files/messages directly to Telegram
telethon_client = None

class SubAgentResult:
    def __init__(self, output: str, status: str = "success", files: Optional[List[str]] = None):
        self.output = output
        self.status = status
        self.files = files or []

class BaseSubAgent:
    name: str = ""
    description: str = ""
    system_prompt: str = ""
    # Per-agent model override. None → fall back to the central MODEL.
    # The coding agent sets this to CODING_MODEL so it runs a different,
    # coding-specialized model than the main Zara agent.
    model: Optional[str] = None

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        raise NotImplementedError("Sub-agents must implement run_task")

    async def _llm_async(self, prompt_or_messages, temperature: float = 0.7, ctx: int = 4096) -> str:
        """
        Queries the LLM using configuration variables.  Uses this agent's
        ``model`` override when set, otherwise the central MODEL.
        """
        from core.config import OLLAMA_URL, MODEL
        _model = self.model or MODEL

        # Prepare messages
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = prompt_or_messages

        payload = {
            "model": _model,
            "messages": messages,
            "stream": False,          # without this Ollama streams NDJSON and
                                       # r.json() dies with "Extra data" — the
                                       # bug that silently broke researcher &
                                       # other _llm_async sub-agents.
            "temperature": temperature,
            "options": {"num_ctx": ctx}
        }
        
        try:
            # Run in executor to not block async thread
            loop = asyncio.get_event_loop()
            r = await loop.run_in_executor(
                None,
                lambda: requests.post(OLLAMA_URL, json=payload, timeout=90)
            )
            if r.status_code == 200:
                # Expect /api/chat layout
                data = r.json()
                if "message" in data:
                    return data["message"]["content"]
                elif "choices" in data:
                    return data["choices"][0]["message"]["content"]
                return data.get("response", "")
            else:
                logger.error(f"Ollama sub-agent query failed: {r.status_code}")
                return ""
        except Exception as e:
            logger.error(f"LLM query exception in sub-agent: {e}")
            return ""

    async def send_to_telegram(self, chat_id: int, message: str):
        """Sends a text message to Telegram using the active Telethon client."""
        if telethon_client:
            try:
                await telethon_client.send_message(chat_id, message)
            except Exception as e:
                logger.error(f"Failed to send sub-agent message to Telegram: {e}")
        else:
            logger.info(f"[Offline Telegram Send to {chat_id}]: {message}")

    async def send_file_to_telegram(self, chat_id: int, filepath: str, caption: Optional[str] = None):
        """Sends a file to Telegram using the active Telethon client."""
        if telethon_client:
            try:
                await telethon_client.send_file(chat_id, filepath, caption=caption)
            except Exception as e:
                logger.error(f"Failed to send sub-agent file to Telegram: {e}")
        else:
            logger.info(f"[Offline Telegram Send File to {chat_id}]: {filepath} (caption: {caption})")

def register(sub_agent: BaseSubAgent):
    """Registers a sub-agent class instance."""
    _AGENT_REGISTRY[sub_agent.name.lower()] = sub_agent
    logger.info(f"Registered sub-agent: '{sub_agent.name}' - {sub_agent.description}")

def list_agents() -> List[Dict]:
    """Lists all registered sub-agents."""
    return [
        {"name": agent.name, "description": agent.description}
        for agent in _AGENT_REGISTRY.values()
    ]

# Owner's pet names for the agents (used constantly in chat). The
# orchestrator sometimes passes these straight through as agent_name —
# resolve them instead of erroring with "not found".
_AGENT_ALIASES = {
    "rhea": "coder",
    "sia": "reasoner",
    "myra": "recruiter",
    "zoya": "researcher",
    "nova": "ml_intern",
}


def pet_name(canonical: str) -> str:
    """Canonical agent name → Owner's pet name (coder→Rhea). Falls back to
    the canonical name capitalised when there's no pet alias."""
    rev = {v: k for k, v in _AGENT_ALIASES.items()}
    return rev.get(canonical, canonical).replace("_", " ").title()


# Short, friendly lead-ins so a delivered result reads like Zara handing
# it over — not a raw "✅ Rhea (coder) done (saved to …)" plumbing dump
# (Owner's call 2026-06-14: clean content, Zara frames it).
_AGENT_INTRO_TEMPLATES = {
    "coder": "Here's what {pet} put together 👇",
    "reasoner": "{pet}'s take 👇",
    "researcher": "{pet}'s roundup 👇",
    "recruiter": "{pet}'s report 👇",
    "ml_intern": "{pet}'s ML brief 👇",
}


def format_agent_delivery(canonical: str, output: str,
                          status: str = "success") -> str:
    """Format a finished sub-agent's result for delivery to the user: a
    short Zara-voice intro line, then the agent's actual content — no
    raw envelope, no 'saved to agent_workspaces/…' noise. Errors get an
    honest one-liner instead of a fake-success dump."""
    pet = pet_name(canonical)
    body = (output or "").strip() or "(no output)"
    if status == "success":
        intro = _AGENT_INTRO_TEMPLATES.get(
            canonical, "{pet}'s done 👇").format(pet=pet)
        return f"{intro}\n\n{body}"
    return f"⚠️ {pet} hit a snag:\n\n{body}"


# A successful result longer than this many chars is delivered as a .md
# FILE attachment instead of a wall of chunked messages — so Owner isn't
# scrolling forever to get to the top of Nova's news brief (his call
# 2026-06-15). Shorter results, and all errors, stay inline.
_FILE_DELIVERY_THRESHOLD = 1500

_AGENT_REPORT_TITLES = {
    "coder": "{pet}'s Work",
    "reasoner": "{pet}'s Analysis",
    "researcher": "{pet}'s Research Roundup",
    "recruiter": "{pet}'s Report",
    "ml_intern": "{pet}'s ML Brief",
}


def _write_report_md(canonical: str, body: str) -> str:
    """Write a sub-agent's result to a titled .md file in a temp dir and
    return the path. Caller deletes it after sending."""
    pet = pet_name(canonical)
    title = _AGENT_REPORT_TITLES.get(canonical, "{pet}'s Report").format(pet=pet)
    stamp = _time.strftime("%Y-%m-%d %H:%M")
    content = f"# {title}\n\n_{stamp}_\n\n{body.strip()}\n"
    safe = "".join(c if c.isalnum() else "_" for c in title).strip("_")
    fname = f"{safe}_{_time.strftime('%Y%m%d_%H%M')}.md"
    path = os.path.join(tempfile.gettempdir(), fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def _chunks(text: str, limit: int = 3900) -> List[str]:
    try:
        from gateway.gateway import _chunk_text
        return _chunk_text(text, limit)
    except Exception:
        return [text[i:i + limit] for i in range(0, len(text), limit)] or [text]


async def deliver_agent_result(client, chat_id: int, canonical: str,
                               output: str, status: str = "success") -> None:
    """Deliver a finished sub-agent's text result to Telegram.

    Short results (and any error) go as a normal message. A long, successful
    result is written to a titled .md file and sent as a DOCUMENT with a
    short Zara-voice caption — so a big news/research brief is a clean
    attachment, not an endless scroll. (File-type result attachments, e.g.
    a generated graph, are sent separately by the caller.)
    """
    if client is None or not chat_id:
        return
    chat_id = int(chat_id)
    body = (output or "").strip()
    if status == "success" and len(body) > _FILE_DELIVERY_THRESHOLD:
        pet = pet_name(canonical)
        caption = _AGENT_INTRO_TEMPLATES.get(
            canonical, "{pet}'s done").format(pet=pet).replace("👇", "📄")
        if "📄" not in caption:
            caption = f"{caption} 📄"
        path = _write_report_md(canonical, body)
        try:
            await client.send_file(chat_id, path, caption=caption)
            return
        except Exception:
            logger.warning("deliver_agent_result: file send failed; "
                           "falling back to text", exc_info=True)
        finally:
            try:
                os.remove(path)
            except Exception:
                pass
    # short result, error, or file-send failure → inline (chunked)
    msg = format_agent_delivery(canonical, output, status)
    for chunk in _chunks(msg):
        try:
            await client.send_message(chat_id, chunk)
        except Exception:
            logger.warning("deliver_agent_result: message send failed")


class SubAgentRunner:
    @staticmethod
    async def run(
        agent_name: str, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        """Runs a registered sub-agent with a task."""
        name = agent_name.lower().strip()
        name = _AGENT_ALIASES.get(name, name)
        if name not in _AGENT_REGISTRY:
            err = f"Error: Sub-agent '{agent_name}' not found."
            logger.error(err)
            return SubAgentResult(output=err, status="error")
        
        agent = _AGENT_REGISTRY[name]
        try:
            logger.info(f"Running sub-agent '{name}' for task: '{task[:80]}...'")
            return await agent.run_task(task, context, chat_id)
        except Exception as e:
            logger.error(f"Sub-agent '{name}' failed during run_task: {e}", exc_info=True)
            return SubAgentResult(output=f"Error executing sub-agent: {e}", status="error")
