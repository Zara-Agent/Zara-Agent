"""One-off: run Nova (ml_intern) on the news task directly and print the full
brief, to verify it now ends with a Sources/references section."""
import asyncio, sys
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.ml_intern_agent  # registers the agent
import agents.subagent_base as sab
from gateway.gateway import Gateway, GatewayConfig
from core.config import MODEL, ALLOWED_CHAT_IDS

gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 0

async def main():
    res = await sab.SubAgentRunner.run(
        "ml_intern",
        "Give Owner a briefing of the biggest ML/AI RESEARCH news from the last ~12 hours",
        {"gateway": gw}, chat_id)
    print("=== STATUS:", res.status, flush=True)
    print("=== OUTPUT START ===", flush=True)
    print(res.output, flush=True)
    print("=== OUTPUT END ===", flush=True)
    low = (res.output or "").lower()
    print("=== has http link:", "http" in low, "| has Sources/References header:",
          ("source" in low or "reference" in low), flush=True)

asyncio.run(main())
