"""Confirm deep_research returns substantive cited content with a broad topic
(isolates engine + web_search quality from the 'last 12 hours' framing)."""
import asyncio, sys
sys.path.insert(0, "/data/data/com.termux/files/home/files")
from agents.deep_research import deep_research, web_search
from agents.subagent_base import BaseSubAgent

# sanity: does web_search itself return anything on the phone?
print("=== raw web_search probe ===", flush=True)
try:
    r = web_search("latest large language model releases 2026", 4)
    print("web_search len:", len(r or ""), "| sample:", (r or "")[:200].replace("\n"," "), flush=True)
except Exception as e:
    print("web_search FAILED:", e, flush=True)

async def main():
    base = BaseSubAgent()
    base.system_prompt = "You are a research analyst."
    async def llm(messages, temperature=0.4, ctx=8192):
        return await base._llm_async(messages, temperature=temperature, ctx=ctx)
    print("\n=== deep_research on broad topic ===", flush=True)
    report, sources = await deep_research(
        "the most important AI and LLM developments in 2026 so far",
        llm, rounds=2, progress=None)
    print("sources found:", len(sources), flush=True)
    for s in sources[:6]: print("  -", s, flush=True)
    print("report length:", len(report), flush=True)
    print("--- report head ---", flush=True)
    print(report[:900], flush=True)

asyncio.run(main())
