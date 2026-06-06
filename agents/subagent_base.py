import logging
import requests
import asyncio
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

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        raise NotImplementedError("Sub-agents must implement run_task")

    async def _llm_async(self, prompt_or_messages, temperature: float = 0.7, ctx: int = 4096) -> str:
        """
        Queries the central LLM (Ollama or Gemini Free) using configuration variables.
        """
        from core.config import OLLAMA_URL, MODEL
        
        # Prepare messages
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = prompt_or_messages

        payload = {
            "model": MODEL,
            "messages": messages,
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

class SubAgentRunner:
    @staticmethod
    async def run(
        agent_name: str, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        """Runs a registered sub-agent with a task."""
        name = agent_name.lower().strip()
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
