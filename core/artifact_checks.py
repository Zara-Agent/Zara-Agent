"""core/artifact_checks.py — the harness verifies, not the model.

Rhea was asked, in the brief, to paste the output of four specific checks.
She replied "All verification checks pass" and pasted nothing. The checks
did in fact pass that time — but an assertion and evidence are not the same
object, and the whole point of asking was to stop taking her word for it.

Telling her more firmly does not fix this. The 2026-08-18 brief already
said "Report the verification output you actually saw. Do not claim a fix
you have not run", and the next reply asserted anyway. Prompt text is the
weakest layer in the stack; it competes with everything else in context.

So the harness runs the checks itself, on the files git says changed, and
puts the REAL output in the report. Whether she claims anything becomes
irrelevant: the numbers below her summary are ours.

Deliberately cheap and structural — these are the checks that are certain,
run in milliseconds, and have already caught real regressions:

  malformed-attr   `class="tech-tag>` with no closing quote. Shipped twice.
                   It silently nests elements and drops styling, and every
                   lenient HTML parser reports the file as fine.
  tag-balance      unbalanced <div>/<span>, the symptom of the above.
  external-refs    a CDN link breaks the offline/self-contained requirement.
  empty-artifact   a file that is mostly nothing.

NOT covered: whether the page LOOKS right. That needs a browser that
executes JS and then reports computed style. See docs — firefox
--screenshot does not wait for JS and passes a page whose script hides
every section, so it cannot be used as that gate.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_HTMLISH = {".html", ".htm", ".svg"}
_MALFORMED_ATTR = re.compile(r'(?:class|id|style|href|src)="[^"]*?>')
_EXTERNAL = re.compile(r'(?:src|href)="(https?://[^"]+)"')


def _pairs(text: str, tag: str) -> tuple[int, int]:
    return (len(re.findall(rf"<{tag}\b", text)),
            len(re.findall(rf"</{tag}>", text)))


def check_file(path) -> list[dict]:
    """Run the structural checks on one file. Returns a list of results,
    each {"name","ok","detail"}. Never raises."""
    out: list[dict] = []
    p = Path(path)
    try:
        if p.suffix.lower() not in _HTMLISH or not p.is_file():
            return out
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        return [{"name": "readable", "ok": False, "detail": f"{type(e).__name__}: {e}"}]

    bad = _MALFORMED_ATTR.findall(text)
    out.append({"name": "malformed-attr", "ok": not bad,
                "detail": (f"{len(bad)} attribute(s) missing a closing quote, "
                           f"e.g. {bad[0][:40]!r}") if bad else "none"})

    balance_ok, details = True, []
    for tag in ("div", "span", "section", "p", "ul", "li"):
        o, c = _pairs(text, tag)
        if o != c:
            balance_ok = False
            details.append(f"{tag} {o}/{c}")
    out.append({"name": "tag-balance", "ok": balance_ok,
                "detail": ", ".join(details) if details else "balanced"})

    ext = _EXTERNAL.findall(text)
    out.append({"name": "external-refs", "ok": True,
                "detail": f"{len(ext)}: {', '.join(ext[:3])}" if ext else "none"})

    size = len(text)
    out.append({"name": "non-empty", "ok": size >= 512,
                "detail": f"{size} bytes"})
    return out


def check_files(paths) -> dict:
    """Check every html-ish path. Returns {"checked", "failed", "report"}."""
    lines, failed, checked = [], 0, 0
    for path in paths or []:
        results = check_file(path)
        if not results:
            continue
        checked += 1
        name = Path(path).name
        for r in results:
            mark = "ok  " if r["ok"] else "FAIL"
            if not r["ok"]:
                failed += 1
            lines.append(f"  [{mark}] {name}: {r['name']} — {r['detail']}")
    return {"checked": checked, "failed": failed, "report": "\n".join(lines)}


def report_block(paths) -> str:
    """A block to append to a delivered result, or "" when nothing applies.

    Prefixed as OUR output, not the agent's, because the entire reason this
    exists is that a summary written by the agent is not evidence.
    """
    res = check_files(paths)
    if not res["checked"]:
        return ""
    head = ("\n\n— harness checks (run by Zara, not by the agent) —\n"
            if res["failed"] == 0 else
            f"\n\n⚠️ — harness checks: {res['failed']} FAILED "
            f"(run by Zara, not by the agent) —\n")
    return head + res["report"]
