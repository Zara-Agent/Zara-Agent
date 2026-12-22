"""Tests for NoRepeatMiddleware, including that it stays quiet on ordinary
chat -- a middleware that fires on everything would poison every turn."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from protocol import SystemMessage, UserMessage  # noqa
from gateway.middleware import MiddlewareChain, TurnContext  # noqa
from gateway.middleware.norepeat import NoRepeatMiddleware  # noqa

FAILS = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        FAILS.append(label)


class S:
    chat_id = 1


def run(mw, user_text, rounds=1):
    msgs = [SystemMessage(content="sys"), UserMessage(content=user_text)]
    tc = TurnContext(session=S(), messages=msgs)
    tc.rounds = rounds
    asyncio.run(MiddlewareChain([mw]).before_model(tc))
    return msgs


td = tempfile.mkdtemp()
boot = Path(td, "bootstrap")
boot.mkdir(parents=True)
(boot / "explicit.md").write_text(
    "- Anime he has ALREADY WATCHED (do not recommend these back to him; "
    "use them as taste signals and call anime_recommend for new "
    "suggestions): Solo Leveling, Frieren, Demon Slayer. (as of 2026-07-30)\n")
mw = NoRepeatMiddleware(memory_dir=td, index_path=str(Path(td, "none.sqlite")))

print("--- fires on a recommendation request ---")
for text in ["recommend me some anime",
             "koi accha anime batao",
             "what should i watch next",
             "suggest a manga"]:
    msgs = run(mw, text)
    check(f"{text!r}", len(msgs) == 3 and "already seen it" in msgs[-1].content)

print("--- names the already-watched titles ---")
msgs = run(mw, "recommend me some anime")
inj = msgs[-1].content
check("lists Solo Leveling", "Solo Leveling" in inj)
check("lists Frieren", "Frieren" in inj)
check("tells her to call the tool", "anime_recommend" in inj)
check("forbids answering from memory", "do not answer from memory" in inj)

print("--- stays quiet otherwise ---")
for text in ["hi baby", "kaisi ho", "what's the weather",
             "recommend me a good laptop", "send me the file",
             "anime kal aayi thi na"]:
    msgs = run(mw, text)
    check(f"silent on {text!r}", len(msgs) == 2,
          f"(injected: {msgs[-1].content[:40]!r})" if len(msgs) > 2 else "")

print("--- only on round 1 ---")
msgs = run(mw, "recommend me some anime", rounds=2)
check("no injection after tools have run", len(msgs) == 2)

print("--- degrades safely with no memory file ---")
mw2 = NoRepeatMiddleware(memory_dir=tempfile.mkdtemp(),
                         index_path="/nonexistent.sqlite")
msgs = run(mw2, "recommend me some anime")
check("no memory -> no injection, no crash", len(msgs) == 2)

print()
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS")
