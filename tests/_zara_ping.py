import asyncio, sys
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.coding_agent, agents.reasoning_agent, agents.ml_intern_agent  # noqa

from gateway.gateway import Gateway, GatewayConfig
from core.config import MODEL, ALLOWED_CHAT_IDS

def main():
    # use the REAL orchestrator model, not GatewayConfig's "zara-local" default
    gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
    chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
    async def go():
        res = await gw.handle_user_message(
            chat_id, "hey zara, quick smoke test — are you up? reply in one short line.")
        print("REPLY>>>", (res.assistant_text or "").strip())
    asyncio.run(go())

main()
