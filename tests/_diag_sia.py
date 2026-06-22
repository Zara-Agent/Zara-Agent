import asyncio, sys
sys.path.insert(0, '/data/data/com.termux/files/home/files')
from gateway.gateway import Gateway
from gateway.skill import CallContext
from gateway.session import Session
import agents.coding_agent, agents.reasoning_agent, agents.hiring_agent, agents.researcher_agent, agents.ml_intern_agent
from agents import subagent_base as sab

class FakeClient:
    def __init__(self): self.messages=[]; self.files=[]
    async def send_message(self, c, t):
        self.messages.append((c,t)); print(f'\n[DELIVERED msg len={len(t)}]:\n', t[:600])
    async def send_file(self, c, p, caption=None):
        self.files.append((c,p)); print('[DELIVERED file]', p)

sab.telethon_client = FakeClient()

# build gateway in SYNC context (from_config uses run_until_complete internally)
gw = Gateway.from_config()

async def run_one(pet, task):
    sk = gw.registry.get('run_agent')
    ctx = CallContext(gateway=gw, session=Session(chat_id=999), chat_id=999)
    print(f'\n==================== {pet} ====================')
    out = await sk.call({'agent_name': pet, 'task': task}, ctx=ctx)
    print('IMMEDIATE:', out[:200])
    for _ in range(120):
        tasks=[t for t in getattr(gw,'_agent_tasks',set()) if not t.done()]
        if not tasks: break
        await asyncio.gather(*tasks, return_exceptions=True)
    print(f'[{pet}] deliveries: msgs={len(sab.telethon_client.messages)} files={len(sab.telethon_client.files)}')
    sab.telethon_client.messages.clear(); sab.telethon_client.files.clear()

async def main():
    await run_one('sia', 'In one short sentence: what is 17*23? Just give the number.')

asyncio.run(main())
