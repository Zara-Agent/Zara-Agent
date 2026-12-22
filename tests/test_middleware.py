"""Tests for the gateway middleware contract."""
import asyncio
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from gateway.middleware import Middleware, MiddlewareChain, TurnContext  # noqa

FAILS = []


def check(label, got, want):
    if got != want:
        FAILS.append(f"{label}: got {got!r} want {want!r}")
        print(f"  FAIL {label}: got {got!r} want {want!r}")
    else:
        print(f"  ok   {label}")


def ctx():
    class S:
        chat_id = 42
    return TurnContext(session=S(), messages=[])


# ---------------------------------------------------------------- ordering
class Recorder(Middleware):
    def __init__(self, tag, log):
        self.name, self.log = tag, log

    def before_turn(self, tc):
        self.log.append(f"before_turn:{self.name}")

    def before_model(self, tc):
        self.log.append(f"before_model:{self.name}")

    def after_tool(self, tc, call, content, ok):
        self.log.append(f"after_tool:{self.name}")
        return None

    def after_turn(self, tc, final_text):
        self.log.append(f"after_turn:{self.name}")
        return None


print("--- onion ordering ---")
log = []
chain = MiddlewareChain([Recorder("A", log), Recorder("B", log)])
tc = ctx()
asyncio.run(chain.before_turn(tc))
asyncio.run(chain.before_model(tc))
asyncio.run(chain.after_tool(tc, None, "x", True))
asyncio.run(chain.after_turn(tc, "hi"))
check("before_turn in order", log[0:2], ["before_turn:A", "before_turn:B"])
check("before_model in order", log[2:4], ["before_model:A", "before_model:B"])
check("after_tool reversed", log[4:6], ["after_tool:B", "after_tool:A"])
check("after_turn reversed", log[6:8], ["after_turn:B", "after_turn:A"])

# ------------------------------------------------------------- rewriting
print("--- rewriting ---")


class Rewrite(Middleware):
    name = "rewrite"

    def after_turn(self, tc, final_text):
        return final_text + "!"

    def after_tool(self, tc, call, content, ok):
        return (str(content) + "?", False)


chain = MiddlewareChain([Rewrite()])
check("after_turn rewrites", asyncio.run(chain.after_turn(ctx(), "hi")), "hi!")
check("after_tool rewrites",
      asyncio.run(chain.after_tool(ctx(), None, "res", True)), ("res?", False))

print("--- a middleware returning None must not clobber ---")
chain = MiddlewareChain([Rewrite(), Recorder("N", [])])
check("None preserves prior rewrite",
      asyncio.run(chain.after_turn(ctx(), "hi")), "hi!")

print("--- chained rewrites compose in reverse order ---")


class Suffix(Middleware):
    def __init__(self, s):
        self.name, self.s = f"suffix{s}", s

    def after_turn(self, tc, final_text):
        return final_text + self.s


chain = MiddlewareChain([Suffix("A"), Suffix("B")])
# reversed: B runs first, then A
check("reverse compose", asyncio.run(chain.after_turn(ctx(), "x")), "xBA")

# --------------------------------------------------------- fault isolation
print("--- a broken middleware must not break the turn ---")


class Broken(Middleware):
    name = "broken"

    def before_turn(self, tc):
        raise RuntimeError("boom")

    def after_turn(self, tc, final_text):
        raise RuntimeError("boom")

    def after_tool(self, tc, call, content, ok):
        raise RuntimeError("boom")


chain = MiddlewareChain([Broken(), Rewrite()])
tc = ctx()
try:
    asyncio.run(chain.before_turn(tc))
    print("  ok   before_turn survived a raising middleware")
except Exception as e:
    FAILS.append(f"before_turn propagated: {e}")
    print(f"  FAIL before_turn propagated: {e}")
check("after_turn still applies the healthy middleware",
      asyncio.run(chain.after_turn(ctx(), "hi")), "hi!")
check("after_tool still applies the healthy middleware",
      asyncio.run(chain.after_tool(ctx(), None, "r", True)), ("r?", False))

# ------------------------------------------------------------------ async
print("--- async hooks are awaited ---")


class AsyncMW(Middleware):
    name = "async"

    async def after_turn(self, tc, final_text):
        await asyncio.sleep(0)
        return final_text.upper()


check("async after_turn", asyncio.run(MiddlewareChain([AsyncMW()]).after_turn(ctx(), "hi")), "HI")

print("--- empty chain is a no-op ---")
chain = MiddlewareChain()
check("empty after_turn", asyncio.run(chain.after_turn(ctx(), "hi")), "hi")
check("empty after_tool", asyncio.run(chain.after_tool(ctx(), None, "r", True)), ("r", True))

print()
if FAILS:
    print(f"FAILED {len(FAILS)}:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")
