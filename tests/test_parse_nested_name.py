import json
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
from protocol import parse  # noqa: E402

fails = []


def check(label, text, want_name, want_args=None):
    pr = parse(text)
    if not pr.calls:
        fails.append(f"{label}: parser saw 0 calls")
        print(f"  FAIL {label}: 0 calls")
        return
    c = pr.calls[0]
    got = c.name if c.ok else f"<not-ok {c.error}>"
    ok = (got == want_name)
    if want_args is not None and ok:
        ok = (c.arguments == want_args)
    if not ok:
        fails.append(f"{label}: got name={got!r} args={c.arguments!r}")
    print(f"  {'ok  ' if ok else 'FAIL'} {label}: name={got!r} args={c.arguments!r}")


inner = {"name": "web_search",
         "arguments": {"query": "AI ML news", "max_results": 10}}

print("--- the glm-5.2 shape (the actual bug) ---")
check("glm stringified-name",
      "<tool_call>\n" + json.dumps({"name": json.dumps(inner)}) + "\n</tool_call>",
      "web_search", {"query": "AI ML news", "max_results": 10})

print("--- shapes that already worked must keep working ---")
check("plain hermes",
      "<tool_call>\n" + json.dumps(inner) + "\n</tool_call>",
      "web_search", {"query": "AI ML news", "max_results": 10})
check("openai function wrapper",
      "<tool_call>\n" + json.dumps(
          {"type": "function", "function": inner}) + "\n</tool_call>",
      "web_search")
check("arguments as json string",
      "<tool_call>\n" + json.dumps(
          {"name": "web_search",
           "arguments": json.dumps({"query": "AI ML news"})}) + "\n</tool_call>",
      "web_search", {"query": "AI ML news"})

print("--- negative controls: these must NOT become tool calls ---")
neg = [
    ("prose only", "Here is the news, no tools needed."),
    ("json that isn't a call",
     '<tool_call>\n{"foo": "bar", "baz": 1}\n</tool_call>'),
]
for label, text in neg:
    pr = parse(text)
    bad = [c for c in pr.calls if c.ok]
    if bad:
        fails.append(f"{label}: unexpectedly parsed {bad[0].name!r}")
        print(f"  FAIL {label}: parsed {bad[0].name!r}")
    else:
        print(f"  ok   {label}: no valid call (as intended)")

# a genuinely unknown tool name must still come through as that name,
# not get swallowed by the unwrap path
check("real unknown tool still surfaces",
      '<tool_call>\n{"name": "not_a_real_tool", "arguments": {}}\n</tool_call>',
      "not_a_real_tool")

print()
if fails:
    print("FAILED %d:" % len(fails))
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")
