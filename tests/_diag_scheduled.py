"""E2E: NL 'daily news' request → schedule_agent_task → stored tasks →
tick fires the real agents → clean framed delivery."""
import asyncio, sys, time, tempfile
from pathlib import Path
sys.path.insert(0, "/data/data/com.termux/files/home/files")
import agents.coding_agent, agents.reasoning_agent, agents.ml_intern_agent  # noqa
import agents.researcher_agent  # researcher  # noqa
import agents.subagent_base as sab
from cron import scheduled_agents as scha
from gateway.gateway import Gateway, GatewayConfig
from core.config import MODEL, ALLOWED_CHAT_IDS


class FakeClient:
    def __init__(self): self.messages=[]; self.files=[]
    async def send_message(self, c, t): self.messages.append((c, t))
    async def send_file(self, c, p, caption=None): self.files.append((c, p))


# temp store so we don't pollute the live bot's scheduled tasks
scha._STORE_PATH = Path(tempfile.mkdtemp()) / "scheduled_agents.json"

gw = Gateway.from_config(GatewayConfig(model=MODEL, num_ctx=8192))
fake = FakeClient()
sab.telethon_client = fake
scha.telethon_client = fake
scha.gateway = gw
chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780


async def main():
    print("=== STEP 1: NL scheduling request ===", flush=True)
    msg = ("set up a daily briefing: have zoya send me the biggest tech news, "
           "and nova the biggest ML/AI research news, every day at 10am and 10pm.")
    print("USER:", msg, flush=True)
    res = await gw.handle_user_message(chat_id, msg)
    print("ORCH:", (res.assistant_text or "").strip()[:240], flush=True)
    # drain any delegation tasks
    for _ in range(60):
        live=[t for t in getattr(gw,"_agent_tasks",[]) if not t.done()]
        if not live: break
        await asyncio.gather(*live, return_exceptions=True)

    print("\n=== STEP 2: stored scheduled tasks ===", flush=True)
    tasks = scha.list_tasks(chat_id)
    for t in tasks:
        print(f"  - {t['agent']} @ {t['schedule']}: {t['task'][:70]}", flush=True)
    agents_set = {t["agent"] for t in tasks}
    print(f"tasks: {len(tasks)}  agents: {agents_set}", flush=True)

    if not tasks:
        print(">>> FAIL: no scheduled tasks created (gemma didn't use schedule_agent_task)", flush=True)
        return

    print("\n=== STEP 3: force due + tick (real agent run) ===", flush=True)
    data = scha._load()
    for t in data:
        t["next_fire"] = time.time() - 1
    scha._save(data)
    status = await scha.tick()
    print("tick:", status, flush=True)
    # drain the background agent runs
    for _ in range(300):
        live=[t for t in scha._running if not t.done()]
        if not live: break
        await asyncio.gather(*live, return_exceptions=True)

    print(f"\n=== STEP 4: deliveries ({len(fake.messages)}) ===", flush=True)
    for _, m in fake.messages:
        print("  DELIVERED:", m[:300].replace("\n"," | "), flush=True)
    clean = all("agent_workspaces" not in m and "✅ " not in m for _, m in fake.messages)
    print(f"\n>>> tasks_created={len(tasks)} delivered={len(fake.messages)} clean_format={clean}", flush=True)

asyncio.run(main())
