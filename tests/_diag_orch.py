import asyncio, sys
sys.path.insert(0, '/data/data/com.termux/files/home/files')
from gateway.gateway import Gateway
from gateway.skill import CallContext
from gateway.session import Session
from core.config import MODEL
import agents.coding_agent, agents.reasoning_agent, agents.hiring_agent, agents.researcher_agent, agents.ml_intern_agent
from agents import subagent_base as sab

class FakeClient:
    def __init__(self): self.messages=[]
    async def send_message(self, c, t):
        self.messages.append((c,t)); print(f'\n[SIA RESULT DELIVERED len={len(t)}]:\n{t[:300]}')
    async def send_file(self, c, p, caption=None): pass
sab.telethon_client = FakeClient()
gw = Gateway.from_config()
# FIX harness: orchestrator must use the real model (from_config defaults to a placeholder)
gw.loop.model = MODEL
gw.model = MODEL
print('orchestrator model =', gw.loop.model)

async def ask(q):
    sess = gw.session_for(999)
    ctx = CallContext(gateway=gw, session=sess, chat_id=999)
    print('\nUSER:', q)
    result = await gw.loop.run_turn(sess, q, ctx=ctx)
    tcs = result.tool_calls or []
    delegated = [tc for tc in tcs if (tc.get('name') if isinstance(tc,dict) else '')=='run_agent']
    print('TOOL CALLS:', [ (tc.get('name'), tc.get('arguments',{}).get('agent_name')) if isinstance(tc,dict) else tc for tc in tcs])
    print('DELEGATED TO SIA/REASONER?', any((d.get('arguments',{}).get('agent_name','') in ('sia','reasoner')) for d in delegated))
    print('GEMMA TEXT:', (result.assistant_text or '(none)')[:500])
    for _ in range(180):
        t=[x for x in getattr(gw,'_agent_tasks',set()) if not x.done()]
        if not t: break
        await asyncio.gather(*t, return_exceptions=True)

async def main():
    await ask("Think carefully and reason this through: should I rewrite Zara's memory layer to a vector DB, or keep sqlite+fts5+embeddings? Weigh trade-offs, give a recommendation.")

asyncio.run(main())
