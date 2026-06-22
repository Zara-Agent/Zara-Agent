import asyncio, sys
sys.path.insert(0, '/data/data/com.termux/files/home/files')
from gateway.gateway import Gateway
from core.config import MODEL
import agents.coding_agent, agents.reasoning_agent, agents.hiring_agent, agents.researcher_agent, agents.ml_intern_agent
from agents import subagent_base as sab

class FakeClient:
    def __init__(self): self.messages=[]
    async def send_message(self, c, t):
        self.messages.append((c,t)); print(f'\n[FOLLOW-UP DELIVERED len={len(t)}]:\n{t[:500]}')
    async def send_file(self, c, p, caption=None): pass
sab.telethon_client = FakeClient()
gw = Gateway.from_config()
gw.loop.model = MODEL; gw.model = MODEL

async def main():
    q = ("Think carefully and reason this through: should I rewrite Zara's memory "
         "layer to a vector DB, or keep sqlite+fts5+embeddings? Weigh trade-offs, "
         "give a clear recommendation.")
    print('USER:', q)
    result = await gw.handle_user_message(999, q)
    print('\n=== GEMMA IMMEDIATE REPLY ===\n', (result.assistant_text or '(none)')[:400])
    print('\n=== waiting for guard-fired delegation to deliver... ===')
    for _ in range(180):
        t=[x for x in getattr(gw,'_agent_tasks',set()) if not x.done()]
        if not t: break
        await asyncio.gather(*t, return_exceptions=True)
    print(f'\n=== follow-up deliveries: {len(sab.telethon_client.messages)} ===')

asyncio.run(main())
