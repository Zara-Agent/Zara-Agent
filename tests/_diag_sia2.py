import asyncio, sys
sys.path.insert(0, '/data/data/com.termux/files/home/files')
from gateway.gateway import Gateway
from gateway.skill import CallContext
from gateway.session import Session
import agents.coding_agent, agents.reasoning_agent, agents.hiring_agent, agents.researcher_agent, agents.ml_intern_agent
from agents import subagent_base as sab

class FakeClient:
    def __init__(self): self.messages=[]
    async def send_message(self, c, t):
        self.messages.append((c,t))
        print(f'\n========== DELIVERED (len={len(t)}) ==========\n{t}\n========== END ==========')
    async def send_file(self, c, p, caption=None):
        print('[FILE]', p)

sab.telethon_client = FakeClient()
gw = Gateway.from_config()

async def run_one(pet, task):
    sk = gw.registry.get('run_agent')
    ctx = CallContext(gateway=gw, session=Session(chat_id=999), chat_id=999)
    print(f'\n################### {pet}: {task[:60]} ###################')
    out = await sk.call({'agent_name': pet, 'task': task}, ctx=ctx)
    print('IMMEDIATE:', out[:120])
    for _ in range(180):
        tasks=[t for t in getattr(gw,'_agent_tasks',set()) if not t.done()]
        if not tasks: break
        await asyncio.gather(*tasks, return_exceptions=True)

async def main():
    # a REAL reasoning task (not arithmetic)
    await run_one('sia', "Owner is deciding whether to fine-tune Zara's local model or keep using cloud models via ollama. Give a clear recommendation with the 2-3 key tradeoffs. Be concise.")

asyncio.run(main())
