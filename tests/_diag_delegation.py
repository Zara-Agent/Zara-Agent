"""End-to-end delegation test: orchestrator (gemma) receives work-shaped
requests and must DELEGATE; we capture the async follow-up via a fake client."""
import asyncio, sys, time
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.coding_agent, agents.reasoning_agent, agents.ml_intern_agent  # noqa
import agents.subagent_base as sab

from gateway.gateway import Gateway, GatewayConfig
from core.config import MODEL, ALLOWED_CHAT_IDS


class FakeClient:
    def __init__(self): self.messages = []; self.files = []
    async def send_message(self, chat_id, text): self.messages.append((chat_id, text))
    async def send_file(self, chat_id, path, caption=None): self.files.append((chat_id, path))


async def drain(gw, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        tasks = [t for t in getattr(gw, "_agent_tasks", []) if not t.done()]
        if not tasks:
            return True
        await asyncio.gather(*tasks, return_exceptions=True)
    return False


async def run_case(gw, fake, chat_id, label, message, expect_agent):
    fake.messages.clear(); fake.files.clear()
    print(f"\n=== {label} ===", flush=True)
    print(f"USER: {message}", flush=True)
    res = await gw.handle_user_message(chat_id, message)
    print(f"ORCH (immediate): {(res.assistant_text or '').strip()[:200]}", flush=True)
    fired = any((getattr(tc, 'name', None) or (tc.get('name') if isinstance(tc, dict) else '')) == 'run_agent'
                for tc in (getattr(res, 'tool_calls', None) or []))
    print(f"run_agent fired this turn: {fired}", flush=True)
    await drain(gw)
    delivered = fake.messages
    print(f"delivered follow-ups: {len(delivered)}  files: {len(fake.files)}", flush=True)
    for _, m in delivered:
        print(f"  DELIVERED: {m[:300]}", flush=True)
    hit = any(expect_agent in m.lower() for _, m in delivered)
    verdict = "PASS" if delivered and hit else ("PARTIAL" if delivered else "FAIL")
    print(f">>> {label}: {verdict} (expected '{expect_agent}' in delivery: {hit})", flush=True)
    return verdict


# Gateway.from_config runs run_until_complete internally → build OUTSIDE asyncio.run
gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
sab.telethon_client = FakeClient()
fake = sab.telethon_client
chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780


async def main():
    results = {}
    results["reasoner"] = await run_case(
        gw, fake, chat_id, "REASONER/Sia",
        "should i use sqlite or postgres for zara's memory store? give me the trade-offs and a recommendation.",
        "reasoner")
    results["coder"] = await run_case(
        gw, fake, chat_id, "CODER/Rhea",
        "write a tiny python file tests/_deleg_probe.py with a function add(a,b) returning a+b plus a check add(2,3)==5.",
        "coder")
    print("\n\n========== SUMMARY ==========", flush=True)
    for k, v in results.items():
        print(f"  {k:10s}: {v}", flush=True)

asyncio.run(main())
