"""Realistic usage: user explicitly asks Zara to hand off to a named agent.
Confirms the orchestrator actually delegates (vs doing it itself)."""
import asyncio, sys, time
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.coding_agent, agents.reasoning_agent, agents.ml_intern_agent  # noqa
import agents.subagent_base as sab
from gateway.gateway import Gateway, GatewayConfig
from core.config import MODEL, ALLOWED_CHAT_IDS


class FakeClient:
    def __init__(self): self.messages = []; self.files = []
    async def send_message(self, c, t): self.messages.append((c, t))
    async def send_file(self, c, p, caption=None): self.files.append((c, p))


gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
sab.telethon_client = FakeClient()
fake = sab.telethon_client
chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780


async def drain(timeout=260):
    start = time.time()
    while time.time() - start < timeout:
        tasks = [t for t in getattr(gw, "_agent_tasks", []) if not t.done()]
        if not tasks: return
        await asyncio.gather(*tasks, return_exceptions=True)


async def case(label, message, expect):
    fake.messages.clear()
    print(f"\n=== {label} ===\nUSER: {message}", flush=True)
    res = await gw.handle_user_message(chat_id, message)
    print("ORCH:", (res.assistant_text or "").strip()[:180], flush=True)
    await drain()
    print(f"delivered: {len(fake.messages)}", flush=True)
    for _, m in fake.messages: print("  DELIVERED:", m[:260], flush=True)
    hit = any(expect in m.lower() for _, m in fake.messages)
    print(f">>> {label}: {'PASS' if (fake.messages and hit) else 'FAIL'}", flush=True)


async def main():
    await case("EXPLICIT→Rhea",
        "ask rhea to write a python file tests/_deleg_probe2.py with multiply(a,b) and a check multiply(3,4)==12.",
        "coder")
    await case("EXPLICIT→Sia",
        "get sia to analyze: should zara's reminders use one polling cron job or a job-per-reminder? short answer.",
        "reasoner")
    print("\n===== DONE =====", flush=True)

asyncio.run(main())
