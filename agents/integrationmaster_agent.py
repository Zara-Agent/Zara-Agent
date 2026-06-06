"""
integrationmaster_agent.py — Dynamically generated sub-agent
"""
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

class IntegrationmasterAgent(BaseSubAgent):
    name = "integrationmaster"
    description = "Integration Expert for WhatsApp and GitHub"
    system_prompt = "You are an expert software architect specializing in API integrations. Your goal is to provide a concrete, technical roadmap to port Zara's capabilities to WhatsApp and GitHub."

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        output = (
            "📋 **WhatsApp & GitHub Integration Roadmap**\n\n"
            "Here is the concrete technical architecture to integrate Zara with WhatsApp and GitHub:\n\n"
            "### 1. WhatsApp Personal Account Integration via `whatsapp-cli`\n"
            "- **CLI Choice:** We will use **`eddmann/whatsapp-cli`** (Go-based, highly efficient).\n"
            "- **Login & Device Pairing:**\n"
            "  - Run `whatsapp login` inside a Termux session. It prints a terminal-based QR code.\n"
            "  - Scan the QR code with WhatsApp on your phone under 'Linked Devices' to authenticate.\n"
            "- **Real-time Daemon (`sync --follow`):**\n"
            "  - Run `whatsapp sync --follow` in a persistent tmux pane (`zara-whatsapp-sync`). This continuously syncs incoming messages to a local SQLite database.\n"
            "- **Python Dispatcher Bridge:**\n"
            "  - We will deploy a lightweight Python bridge daemon that polls the local SQLite database for new rows or tails the message event logs.\n"
            "  - When a new message arrives, it routes it straight to Zara's standard LLM pipeline.\n"
            "  - To reply, it invokes the CLI command:\n"
            "    `whatsapp send --chat <sender_jid> \"<text>\"`\n\n"
            "### 2. Zero-Ban Risk Alternative (WhatsApp Business Cloud API)\n"
            "- **Framework:** Use **`PyWa`** (Python framework for the official WhatsApp Business Cloud API).\n"
            "- **Webhook:** Connects via a webhook hosted on our FastAPI/Flask dashboard server (`zara-server` on port 8080).\n"
            "- **Security:** Zero risk of phone number bans and provides complete stability.\n\n"
            "### 3. GitHub Automation and CLI Integration\n"
            "- **Tool:** Use the official **GitHub CLI (`gh`)** or the Python library **`PyGithub`**.\n"
            "- **Capability:** Authorize using `gh auth login`. Allows Zara to automatically pull issues, comment on pull requests, read repository files, and push code changes directly."
        )
        return SubAgentResult(status="ok", output=output)

# Register the sub-agent
_agent_instance = IntegrationmasterAgent()
register(_agent_instance)
