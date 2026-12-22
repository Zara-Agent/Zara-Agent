"""Behaviour tests for the offload / repair / trim middlewares, against the
real protocol message classes (not stand-ins)."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from protocol import (SystemMessage, UserMessage, AssistantMessage,  # noqa
                      ToolMessage)
from gateway.middleware import MiddlewareChain, TurnContext  # noqa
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


class S:
    chat_id = 99


def ctx(messages=None, num_ctx=8192):
    return TurnContext(session=S(), messages=messages if messages is not None
                       else [], num_ctx=num_ctx)


class Call:
    def __init__(self, name):
        self.name = name


# ------------------------------------------------------------------ offload
print("--- offload ---")
with tempfile.TemporaryDirectory() as td:
    mw = OffloadMiddleware(data_dir=td, threshold_chars=1000,
                           head_chars=100, tail_chars=50)
    tc = ctx()

    small = "x" * 500
    out = asyncio.run(MiddlewareChain([mw]).after_tool(tc, Call("read_file"), small, True))
    check("small result passes through untouched", out == (small, True))

    big = "HEAD" + ("y" * 5000) + "TAIL"
    stub, ok = asyncio.run(MiddlewareChain([mw]).after_tool(tc, Call("read_file"), big, True))
    check("big result is replaced", stub != big)
    check("stub is much smaller", len(stub) < 1200, f"(len={len(stub)})")
    check("stub keeps the head", "HEAD" in stub)
    check("stub keeps the tail", "TAIL" in stub)
    check("stub names a real path on disk",
          any(Path(td, "large_tool_results").glob("*.txt")))
    saved = list(Path(td, "large_tool_results").glob("*.txt"))[0]
    check("saved file holds the FULL result",
          saved.read_text() == big, f"({len(saved.read_text())} vs {len(big)})")
    check("stub tells the model how to page", "offset=" in stub)

    # a failed call's error must never be hidden behind a path
    err = "[error] " + ("z" * 5000)
    out_c, out_ok = asyncio.run(
        MiddlewareChain([mw]).after_tool(tc, Call("send_file"), err, False))
    check("failed result is NOT offloaded", out_c == err and out_ok is False)

    # non-str results untouched
    d = {"a": 1}
    out = asyncio.run(MiddlewareChain([mw]).after_tool(tc, Call("x"), d, True))
    check("dict result untouched", out == (d, True))

# ------------------------------------------------------------------- repair
print("--- repair ---")
mw = RepairMiddleware()

# dangling: assistant emits a call, nothing follows
msgs = [SystemMessage(content="sys"),
        UserMessage(content="send it"),
        AssistantMessage(content='sure<tool_call>\n{"name":"send_file"}\n</tool_call>'),
        UserMessage(content="did it work?")]
tc = ctx(msgs)
asyncio.run(MiddlewareChain([mw]).before_turn(tc))
check("dangling call is annotated", "never returned a result" in msgs[2].content)
check("tool_call block is removed", "<tool_call>" not in msgs[2].content)
check("surrounding prose survives", "sure" in msgs[2].content)

# answered: a ToolMessage follows -> must be left alone
orig = 'ok<tool_call>\n{"name":"send_file"}\n</tool_call>'
msgs = [SystemMessage(content="sys"),
        AssistantMessage(content=orig),
        ToolMessage(content="<tool_response>done</tool_response>",
                    name="send_file", tool_call_id="1", ok=True)]
tc = ctx(msgs)
asyncio.run(MiddlewareChain([mw]).before_turn(tc))
check("answered call is left untouched", msgs[1].content == orig)

# unclosed block
msgs = [SystemMessage(content="sys"),
        AssistantMessage(content='hmm <tool_call>\n{"name":"x"'),
        UserMessage(content="?")]
tc = ctx(msgs)
asyncio.run(MiddlewareChain([mw]).before_turn(tc))
check("unclosed block is cleaned", "<tool_call>" not in msgs[1].content)

# clean history untouched
msgs = [SystemMessage(content="sys"), UserMessage(content="hi"),
        AssistantMessage(content="hey")]
before = [m.content for m in msgs]
tc = ctx(msgs)
asyncio.run(MiddlewareChain([mw]).before_turn(tc))
check("clean history untouched", [m.content for m in msgs] == before)

# --------------------------------------------------------------------- trim
print("--- trim ---")
mw = TrimMiddleware(chars_per_token=3.5, reserve_tokens=100, min_keep_recent=2)

# under budget -> no change
msgs = [SystemMessage(content="sys"), UserMessage(content="hi"),
        AssistantMessage(content="hey"), UserMessage(content="now")]
tc = ctx(msgs, num_ctx=8192)
asyncio.run(MiddlewareChain([mw]).before_model(tc))
check("under budget: nothing dropped", len(msgs) == 4)

# over budget -> oldest dropped, system + recent kept
big = "q" * 4000
msgs = [SystemMessage(content="SYSTEM-PROMPT"),
        UserMessage(content="oldest " + big),
        AssistantMessage(content="old " + big),
        UserMessage(content="mid " + big),
        AssistantMessage(content="recent"),
        UserMessage(content="CURRENT-QUESTION")]
tc = ctx(msgs, num_ctx=2048)   # budget ~ (2048-100)*3.5 = 6818 chars
asyncio.run(MiddlewareChain([mw]).before_model(tc))
texts = [m.content for m in msgs]
check("system prompt survives", texts[0] == "SYSTEM-PROMPT")
check("current question survives", texts[-1] == "CURRENT-QUESTION")
check("most recent exchange survives", "recent" in texts[-2])
check("something was dropped", len(msgs) < 6, f"(len={len(msgs)})")
check("a marker explains the gap",
      any("dropped to fit the context window" in t for t in texts))
check("oldest message is gone",
      not any(t.startswith("oldest") for t in texts))

# short conversation must never be mangled
msgs = [SystemMessage(content="s" * 50000), UserMessage(content="hi")]
tc = ctx(msgs, num_ctx=512)
asyncio.run(MiddlewareChain([mw]).before_model(tc))
check("2-message conversation left alone", len(msgs) == 2)

# ------------------------------------------------------------ all together
print("--- all three composed ---")
chain = MiddlewareChain([RepairMiddleware(), TrimMiddleware(), OffloadMiddleware()])
msgs = [SystemMessage(content="sys"),
        AssistantMessage(content='x<tool_call>\n{"name":"a"}\n</tool_call>'),
        UserMessage(content="go")]
tc = ctx(msgs)
asyncio.run(chain.before_turn(tc))
asyncio.run(chain.before_model(tc))
out = asyncio.run(chain.after_tool(tc, Call("t"), "short", True))
final = asyncio.run(chain.after_turn(tc, "done"))
check("composed chain runs clean", final == "done" and out == ("short", True))

print()
if FAILS:
    print(f"FAILED {len(FAILS)}:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")
