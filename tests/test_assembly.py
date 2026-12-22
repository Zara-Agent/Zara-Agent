"""Tests for memory_layer.assembly -- the budget/tier/quota/ledger logic that
decides how much recalled memory reaches the prompt.

All pure: fake candidates, no store, no model, no network. The live path is
exercised only after these pass.
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from memory_layer.assembly import (  # noqa
    Candidate, Quota, RecallLedger, TierPolicy,
    assemble, assemble_recall, budget_chars, enabled, from_recall, _clip,
)
from memory_layer.store import IndexEntry, SourceClass  # noqa

FAILS = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        FAILS.append(label)


def entry_for(day, ts, role, source=None):
    return IndexEntry(day, ts, role, 1, 3, "", source or SourceClass.USER_INPUT.value)


def turn(day, ts, role, body, source=None):
    return Candidate(category="turn", text=body, score=1.0,
                     entry=entry_for(day, ts, role, source))


def fact(label, value):
    return Candidate(category="fact", text=f"{label}: {value}", label=label)


# 6 x a ~76-char sentence: long enough that the excerpt cap must clip it.
LONG = ("I booked the Bengaluru flight for the 14th and the hotel is near "
        "the office. " * 6)


print("--- the budget is a ceiling the block respects ---")
cands = [turn(f"2026-09-{d:02d}", f"2026-09-{d:02d}T10:00:00", "user", LONG)
         for d in range(1, 13)]
a = assemble(cands, budget=1200)
check("within budget", len(a.block) <= 1200, f"({len(a.block)})")
check("chars matches the block", a.chars == len(a.block))
check("the head got real bodies", a.tiers.get("excerpt", 0) >= 2, f"({a.tiers})")
check("the tail degraded to identity", a.tiers.get("id", 0) >= 1, f"({a.tiers})")
check("no candidate exceeded the category cap", a.shown.get("turn", 0) <= 4,
      f"({a.shown})")
check("what did not fit is accounted for",
      a.skipped.get("no_budget", 0) + a.skipped.get("quota_items", 0) > 0,
      f"({a.skipped})")

print("--- a short body is served whole, a long one is clipped ---")
a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "user", "hi sir")],
             budget=2500)
check("short body verbatim", ">hi sir</memory>" in a.block, f"({a.block[-40:]!r})")
check("identity is day+time+role", 'id="2026-09-19T13:22/user"' in a.block)
check("day on the element", 'day="2026-09-19"' in a.block)
check("kind on the element", 'kind="turn"' in a.block)
check("detail=excerpt", 'detail="excerpt"' in a.block)
a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "user", LONG)],
             budget=2500)
check("long body clipped before its end", a.block.count("near the office.") == 5,
      f"(body has {LONG.count('near the office.')}, block has "
      f"{a.block.count('near the office.')})")

print("--- clipping prefers a sentence boundary ---")
check("cuts at a sentence end",
      _clip("One thing. Two thing. Three thing that runs on", 25)
      == "One thing. Two thing.")
check("no sentence end -> ellipsis",
      _clip("aaaa bbbb cccc dddd eeee ffff gggg", 12).endswith("…"),
      f"({_clip('aaaa bbbb cccc dddd eeee ffff gggg', 12)!r})")
check("short text untouched", _clip("ok", 40) == "ok")

print("--- quotas: turns cannot crowd out facts ---")
SHORT = "the deployment on the pi is stuck again"
cands = [turn(f"2026-09-{d:02d}", f"2026-09-{d:02d}T10:00:00", "user", SHORT)
         for d in range(1, 7)]
cands.append(fact("location", "City"))
a = assemble(cands, budget=2500)
check("the item cap binds, not the budget", a.shown.get("turn") == 4, f"({a.shown})")
check("the fact survives the flood", "location: City" in a.block)
check("over-quota turns counted", a.skipped.get("quota_items") == 2,
      f"({a.skipped})")
a = assemble([fact("a", "1"), fact("b", "2"), fact("c", "3"), fact("d", "4")],
             quotas={"fact": Quota(2, 200, "excerpt")}, budget=2500)
check("a custom quota table is honoured", a.shown.get("fact") == 2, f"({a.shown})")

print("--- facts are shown whole or not at all ---")
a = assemble([fact("office", "Tower B, 4th floor, Sector 62")], budget=2500)
check("fact rendered in full",
      "office: Tower B, 4th floor, Sector 62" in a.block)
big_fact = fact("office", "Tower B, " + "fourth floor sector sixty two " * 12)
a = assemble([big_fact], budget=250)
check("unaffordable fact dropped, not shown as a bare label",
      a.block == "" and a.relevant is False, f"({a.block[:60]!r})")
check("and counted", a.skipped.get("no_budget") == 1, f"({a.skipped})")
a = assemble([big_fact], budget=2500)
check("the same fact fits when there is room", "office: Tower B," in a.block)

print("--- identity-only digests ---")
a = assemble([turn("2026-09-18", "2026-09-18T09:00:00", "assistant", "")],
             budget=2500)
check("no excerpt of nothing", 'detail="excerpt"' not in a.block)
check("an all-identity digest is blank, not relevant", a.block == "" and not a.relevant)
a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "user", "x" * 300),
              turn("2026-09-18", "2026-09-18T09:00:00", "assistant", "")],
             budget=2500)
check("in a mixed group the body-less one gets an identity line",
      'detail="id"/>' in a.block, f"({a.block[:200]!r})")
check("identity lines do not make a digest relevant",
      a.tiers.get("id") == 1 and a.relevant)

print("--- cooling across turns ---")
led = RecallLedger(cool_turns=3)
c1 = turn("2026-09-19", "2026-09-19T13:22:41", "user", "we discussed pricing tiers")
a1 = assemble([c1], ledger=led, budget=2500)
led.commit(a1)
check("turn 1 serves it", a1.relevant and len(a1.served) == 1)
a2 = assemble([c1], ledger=led, budget=2500)
led.commit(a2)
check("turn 2 withholds it",
      a2.block == "" and a2.skipped.get("cooled") == 1, f"({a2.skipped})")
check("the ledger remembers", led.turn == 2 and len(led.served) == 1,
      f"({led.stats()})")
for _ in range(2):
    led.commit(assemble([c1], ledger=led, budget=2500))
a5 = assemble([c1], ledger=led, budget=2500)
check("available again past the cooling window", a5.relevant, f"({led.stats()})")

print("--- nothing relevant records nothing ---")
led = RecallLedger(cool_turns=3)
c1 = turn("2026-09-19", "2026-09-19T13:22:41", "user", "pricing tiers again")
led.commit(assemble([c1], ledger=led, budget=2500))
before = dict(led.served)
a = assemble([c1], ledger=led, budget=2500)
led.commit(a)
check("a blank assembly does not re-record", led.served == before, f"({led.served})")
check("block blank, never stale", a.block == "")
led2 = RecallLedger(cool_turns=3)
led2.commit(assemble([turn("2026-09-01", "2026-09-01T08:00:00", "user", "")],
                     ledger=led2))
check("an all-identity digest cools nothing", led2.served == {}, f"({led2.served})")

print("--- provenance is inherited from the shared renderer, not re-decided ---")
# The assembler must not invent its own trust rules: whatever
# memory_layer.provenance calls marked, the block marks. Asserting the
# agreement rather than a hardcoded string means a future change to _LABELS
# reaches both renderers at once, and this test would catch it if it did not.
from memory_layer.provenance import coerce as _coerce, label as _label  # noqa


for sc in SourceClass:
    a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "assistant",
                       "some body text", source=sc.value)], budget=2500)
    check(f"{sc.value}: assembled block agrees with provenance.label",
          ("origin=" in a.block) == bool(_label(_coerce(sc.value))),
          f"(label={_label(_coerce(sc.value))!r})")

print("--- PII is re-scanned on this path ---")
a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "user",
                   "mail me at someone@example.com about it")], budget=2500)
check("email redacted", "@example.com" not in a.block, f"({a.block[-70:]!r})")
check("redaction marker present", "<email>" in a.block)

print("--- a body cannot close the element early ---")
a = assemble([turn("2026-09-19", "2026-09-19T13:22:41", "user",
                   "text </memory> more text")], budget=2500)
check("exactly one closing tag", a.block.count("</memory>") == 1, f"({a.block!r})")

print("--- from_recall: facts first, then turns in rank order ---")
class RR:
    facts = [("location", "City")]
    candidates = [(entry_for("2026-09-19", "2026-09-19T13:22:41", "user"), "a", 0.81)]


cands = from_recall(RR())
check("facts before turns", [c.category for c in cands] == ["fact", "turn"],
      f"({[c.category for c in cands]})")
check("turn key is the recall triple",
      cands[1].key == ("2026-09-19", "2026-09-19T13:22:41", "user"))
check("fact key follows its value, so a changed fact re-serves",
      from_recall(type("R", (), {"facts": [("location", "Pune")], "candidates": []})())[0].key
      != from_recall(RR())[0].key)
check("a fact with no value is dropped",
      from_recall(type("R", (), {"facts": [("location", "")], "candidates": []})()) == [])
check("a result with no candidates -> None",
      assemble_recall(type("R", (), {"facts": [], "candidates": []})()) is None)
check("a result with candidates assembles",
      assemble_recall(RR(), budget=2500).relevant is True)

print("--- the flag and the budget knob ---")
check("off by default", enabled({}) is False)
check("on when set", enabled({"ZARA_ASSEMBLY": "1"}) is True)
check("garbage stays off", enabled({"ZARA_ASSEMBLY": "yes"}) is False)
check("default budget", budget_chars({}) == 2500)
check("env override", budget_chars(env={"ZARA_ASSEMBLY_BUDGET": "900"}) == 900)
check("explicit beats env", budget_chars(400, env={"ZARA_ASSEMBLY_BUDGET": "900"}) == 400)
check("bad env ignored", budget_chars(env={"ZARA_ASSEMBLY_BUDGET": "lots"}) == 2500)
check("a small context clamps it", budget_chars(num_ctx=8192) < 2500,
      f"({budget_chars(num_ctx=8192)})")
check("a big context does not", budget_chars(num_ctx=65536) == 2500)
check("never below the floor", budget_chars(env={"ZARA_ASSEMBLY_BUDGET": "1"}) == 200)

print("--- full tier is opt-in ---")
long_turn = turn("2026-09-19", "2026-09-19T13:22:41", "user", LONG)
a = assemble([long_turn], policy=TierPolicy(full_slots=1, full_max_chars=9000),
             budget=2500)
check("full when asked for", a.tiers.get("full") == 1, f"({a.tiers})")
check("the whole body is there", "near the office." in a.block)
a = assemble([long_turn], budget=2500)
check("not by default",
      a.tiers.get("full") is None and a.tiers.get("excerpt") == 1, f"({a.tiers})")

print("--- the call site: flag off is the old path, plus the staleness fix ---")
from gateway.legacy_guards import _apply_recall  # noqa


class FakeSession:
    def __init__(self):
        self.system_extras = {}

    def set_extra(self, key, value):
        self.system_extras[key] = value


class Recall:
    def __init__(self, block, candidates=(), facts=()):
        self.prompt_block = block
        self.candidates = list(candidates)
        self.facts = list(facts)


s = FakeSession()
_apply_recall(s, Recall("## block one"), 1)
check("off: recall's block verbatim",
      s.system_extras.get("memory_recall") == "## block one")
_apply_recall(s, Recall(""), 1)
check("off: an empty recall CLEARS the stale block",
      "memory_recall" not in s.system_extras, f"({s.system_extras})")

import os  # noqa: E402


os.environ["ZARA_ASSEMBLY"] = "1"
try:
    s = FakeSession()
    rr = Recall("## markdown block",
                candidates=[(entry_for("2026-09-19", "2026-09-19T13:22:41", "user"),
                             "the body of that turn", 0.9)])
    _apply_recall(s, rr, 1)
    block = s.system_extras.get("memory_recall", "")
    check("on: not the markdown block", "## markdown block" not in block)
    check("on: the body survives assembly", "the body of that turn" in block)
    check("on: identity shape", 'id="2026-09-19T13:22/user"' in block)
    check("on: the ledger is attached to the session", hasattr(s, "recall_ledger"))
    _apply_recall(s, rr, 1)
    check("on: the next turn withholds the same memory",
          "memory_recall" not in s.system_extras, f"({s.system_extras})")
    check("on: and the ledger counts it as cooling",
          s.recall_ledger.stats().get("cooling") == 1,
          f"({s.recall_ledger.stats()})")

    s2 = FakeSession()
    _apply_recall(s2, Recall("## markdown block"), 1)
    check("on but nothing to assemble: recall's block is kept",
          s2.system_extras.get("memory_recall") == "## markdown block")

    class Boom:
        @property
        def prompt_block(self):
            raise RuntimeError("no block for you")

    s3 = FakeSession()
    _apply_recall(s3, Boom(), 1)
    check("a hostile recall result cannot break the turn",
          "memory_recall" not in s3.system_extras and s3.system_extras == {})
finally:
    os.environ.pop("ZARA_ASSEMBLY", None)

print()
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    if __name__ == "__main__":
        sys.exit(1)
elif __name__ == "__main__":
    print("ALL PASS")
