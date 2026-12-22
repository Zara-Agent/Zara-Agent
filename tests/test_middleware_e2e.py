"""End-to-end: a real AgentLoop turn with middleware attached.

Proves the hooks fire in the actual loop -- not just in isolation -- and that
what the middleware changes is what the MODEL ends up seeing.
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from gateway import Skill, SkillRegistry, Session, AgentLoop, LLMResponse  # noqa
from gateway.middleware import Middleware  # noqa
from gateway.middleware.offload import OffloadMiddleware  # noqa
from gateway.middleware.repair import RepairMiddleware  # noqa
from gateway.middleware.trim import TrimMiddleware  # noqa

FAILS = []


def check(label, cond, detail=""):
    if cond:
        print(f"  ok   {label}")
    else:
        FAILS.append(f"{label} {detail}")
        print(f"  FAIL {label} {detail}")


def _mock(responses):
    seen = []
    q = list(responses)
    i = {"n": 0}

    async def call(req):
        seen.append(req.messages)
        r = q[i["n"]] if i["n"] < len(q) else LLMResponse(content="(no more)")
        i["n"] += 1
        return r
    return call, seen


BIG = "START" + ("z" * 30000) + "FINISH"


def _registry():
    reg = SkillRegistry()

    def dump(args, *, ctx):
        return BIG
    reg.add(Skill("dump", "return a big blob", {"properties": {}},
                  dump, always_on=True))
    return reg


print("--- offload inside a real turn ---")
with tempfile.TemporaryDirectory() as td:
    call, seen = _mock([
        LLMResponse(content='<tool_call>\n{"name": "dump", "arguments": {}}\n</tool_call>'),
        LLMResponse(content="here you go"),
    ])
    loop = AgentLoop(_registry(), call, model="test", max_tool_rounds=4,
                     middleware=[OffloadMiddleware(data_dir=td,
                                                   threshold_chars=2000,
                                                   head_chars=100,
                                                   tail_chars=50)])
    res = asyncio.run(loop.run_turn(Session(chat_id=7), "dump it"))

    round2 = " ".join(m.get("content", "") for m in seen[1])
    check("model did NOT receive the 30k blob", BIG not in round2)
    check("model received the stub instead", "too large to inline" in round2)
    check("stub preserved the head", "START" in round2)
    check("stub preserved the tail", "FINISH" in round2)
    saved = list(Path(td, "large_tool_results").glob("*.txt"))
    check("full blob is on disk", saved and saved[0].read_text() == BIG)
    check("turn still completed normally", res.assistant_text == "here you go")

print("--- trim inside a real turn ---")
call, seen = _mock([LLMResponse(content="ok")])
sess = Session(chat_id=8)
# stuff history well past a tiny context window
for n in range(12):
    t = sess.begin_turn(f"question {n} " + "w" * 3000)
    t.assistant_text = f"answer {n} " + "w" * 3000
loop = AgentLoop(_registry(), call, model="test", num_ctx=2048,
                 max_tool_rounds=2,
                 middleware=[TrimMiddleware(reserve_tokens=100,
                                            min_keep_recent=2)])
res = asyncio.run(loop.run_turn(sess, "FINAL-QUESTION"))
sent = seen[0]
joined = " ".join(m.get("content", "") for m in sent)
check("current question survived", "FINAL-QUESTION" in joined)
check("a gap marker was inserted",
      "dropped to fit the context window" in joined)
check("oldest turn was dropped", "question 0 " not in joined)
check("prompt is within a sane bound", len(joined) < 40000,
      f"(len={len(joined)})")

print("--- repair inside a real turn ---")
call, seen = _mock([LLMResponse(content="ok")])
sess = Session(chat_id=9)
t = sess.begin_turn("send the file")
t.assistant_text = 'sure<tool_call>\n{"name":"dump","arguments":{}}\n</tool_call>'
loop = AgentLoop(_registry(), call, model="test", max_tool_rounds=2,
                 middleware=[RepairMiddleware()])
res = asyncio.run(loop.run_turn(sess, "did it send?"))
# Scope to the conversation, NOT the system prompt: the system prompt
# legitimately contains a literal <tool_call> block as the format
# instruction, so asserting over the whole request would always fail.
convo = " ".join(m.get("content", "") for m in seen[0]
                 if m.get("role") != "system")
check("dangling call annotated in history", "never returned a result" in convo)
check("raw tool_call block not shown to model", "<tool_call>" not in convo)
check("system prompt still carries the format instruction",
      any("<tool_call>" in m.get("content", "") for m in seen[0]
          if m.get("role") == "system"))

print("--- a broken middleware cannot break a real turn ---")


class Broken(Middleware):
    name = "broken"

    def before_turn(self, tc):
        raise RuntimeError("boom")

    def before_model(self, tc):
        raise RuntimeError("boom")

    def after_tool(self, tc, call, content, ok):
        raise RuntimeError("boom")

    def after_turn(self, tc, final_text):
        raise RuntimeError("boom")


call, _ = _mock([
    LLMResponse(content='<tool_call>\n{"name": "dump", "arguments": {}}\n</tool_call>'),
    LLMResponse(content="survived"),
])
loop = AgentLoop(_registry(), call, model="test", max_tool_rounds=4,
                 middleware=[Broken()])
res = asyncio.run(loop.run_turn(Session(chat_id=10), "go"))
check("turn completed despite a middleware raising on every hook",
      res.assistant_text == "survived", f"(got {res.assistant_text!r})")

print()
if FAILS:
    print(f"FAILED {len(FAILS)}:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")
