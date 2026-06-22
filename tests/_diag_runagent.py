"""Directly invoke the run_agent skill through the live gateway to prove the
async delegation+delivery plumbing works (isolates machinery from the
orchestrator's choice to delegate)."""
import asyncio, sys, time
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.coding_agent, agents.reasoning_agent, agents.ml_intern_agent  # noqa
import agents.subagent_base as sab
from gateway.gateway import Gateway, GatewayConfig
from gateway.skill import CallContext
from gateway.session import Session
from core.config import MODEL, ALLOWED_CHAT_IDS


class FakeClient:
    def __init__(self): self.messages = []; self.files = []
    async def send_message(self, chat_id, text): self.messages.append((chat_id, text))
    async def send_file(self, chat_id, path, caption=None): self.files.append((chat_id, path))


gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
sab.telethon_client = FakeClient()
fake = sab.telethon_client
chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780


async def drain(timeout=240):
    start = time.time()
    while time.time() - start < timeout:
        tasks = [t for t in getattr(gw, "_agent_tasks", []) if not t.done()]
        if not tasks: return True
        await asyncio.gather(*tasks, return_exceptions=True)
    return False


async def main():
    skill = gw.registry.get("run_agent")
    print("run_agent skill present:", skill is not None, flush=True)
    ctx = CallContext(gateway=gw, session=Session(chat_id), chat_id=chat_id)
    # fire reasoner (Sia) directly
    immediate = await skill.fn({"agent_name": "Sia",
        "task": "in 2 sentences: sqlite vs postgres for a single-user local agent memory store?"}, ctx=ctx)
    print("IMMEDIATE RETURN:", str(immediate)[:200], flush=True)
    await drain()
    print(f"\ndelivered follow-ups: {len(fake.messages)}", flush=True)
    for _, m in fake.messages:
        print("  DELIVERED:", m[:400], flush=True)
    ok = bool(fake.messages) and any("reasoner" in m.lower() or "sia" in m.lower() for _, m in fake.messages)
    print(f"\n>>> PLUMBING: {'PASS' if ok else 'FAIL'}", flush=True)

asyncio.run(main())
