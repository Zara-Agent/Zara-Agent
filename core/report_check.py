"""core/report_check.py — does a report match what the tools actually returned?

An unattended run has nobody to catch a made-up line, and the model has shown it
will write one: invented totals, and pages it never managed to load. So the code
checks each line against this run's tool results before it can be saved. Numbers
and links must appear exactly, and most of a line's words must appear somewhere
in the evidence. Lines under a "My suggestions" heading are her own opinion and
are exempt, because they are labelled as opinion.

This catches invention, not bad sources: if a tool returned something old or
wrong, a report repeating it still passes.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

OWN_HEADING = "my suggestions"
_FAILED_WORDS = ("couldn't", "could not", "couldnt", "failed", "timed out", "timeout",
                 "didn't load", "did not load", "not load", "unavailable", "unreachable")
_STOP = frozenset("""
    about above after again all also among and any are because been before being
    below between both but can cannot could did does doing down during each even
    few for from further had has have having here how into its just like more most
    much must new next not now off once only other our out over own same she should
    some still such than that the their them then there these they this those
    through too under until upon very was were what when where which while who why
    will with within without would you your today report
""".split())


def _normalise(text: str) -> str:
    return text.lower().replace(",", "").replace("’", "'")


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z'-]{3,}", text.lower()) if w not in _STOP]


def _host(url: str) -> str:
    return (urlparse(url if "//" in url else f"//{url}").netloc or "").lower().removeprefix("www.")


def check_report(body: str, evidence: str, failed: list[str] | None = None,
                 max_problems: int = 8) -> list[str]:
    """Return the lines that aren't backed by ``evidence``. Empty means clean."""
    ev = _normalise(evidence)
    ev_words = set(_words(ev))
    hosts = [h for h in (_host(u) for u in (failed or [])) if h]
    problems: list[str] = []
    own_section = False

    all_lines = body.splitlines()
    for index, raw in enumerate(all_lines):
        line = raw.strip()
        if len(problems) >= max_problems:
            break
        if not line or set(line) <= set("-|: "):
            continue
        if line.startswith("#"):
            own_section = OWN_HEADING in line.lower()
            continue
        if own_section:
            continue
        lower = line.lower()
        # A heading-like line can name the page, with the failure just below it.
        near = " ".join(all_lines[index:index + 3]).lower()
        for host in hosts:
            if host in lower and not any(w in near for w in _FAILED_WORDS):
                problems.append(f"{line[:90]} (this page failed to load)")
                break
        else:
            text = re.sub(r"^(\d+[.)]|[-*>•])\s*", "", line)
            urls = re.findall(r"https?://[^\s)\]>|]+", text)
            bad = [u for u in urls if u.rstrip(".,").lower().rstrip("/") not in ev]
            plain = re.sub(r"https?://\S+", " ", text)
            numbers = [n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", plain)]
            bad += [n for n in numbers if len(n) >= 2
                    and not re.search(rf"(?<!\d){re.escape(n)}(?!\d)", ev)]
            if bad:
                problems.append(f"{line[:90]} (not in any tool result: {', '.join(bad[:3])})")
                continue
            # An honest "couldn't check" has nothing in the evidence to match.
            if any(w in lower for w in _FAILED_WORDS):
                continue
            words = _words(plain)
            missing = [w for w in words if w not in ev_words]
            if len(words) >= 4 and len(missing) * 2 > len(words):
                problems.append(f"{line[:90]} (mostly not in any tool result)")
    return problems


_SCEPTIC_PROMPT = (
    "You are checking a report written by another AI, which has invented facts "
    "before. The EVIDENCE is everything its tools returned; treat it as the only "
    "truth, and do not use anything you know yourself. Find every factual claim "
    "in the REPORT that the EVIDENCE doesn't directly support, including "
    "invented figures, dates, names, causes, trends and summaries that go "
    "further than the evidence. A report saying it couldn't check something is "
    "fine. Reply with one line per problem, each starting 'UNSUPPORTED: ', "
    "quoting the claim. If everything is supported, reply exactly CLEAN."
)


def strip_own_section(body: str) -> str:
    kept, own = [], False
    for line in body.splitlines():
        if line.lstrip().startswith("#"):
            own = OWN_HEADING in line.lower()
        if not own:
            kept.append(line)
    return "\n".join(kept)


def parse_verdict(reply: str) -> list[str] | None:
    """Claims the sceptic rejected, [] if clean, None if the reply is unusable."""
    text = (reply or "").strip()
    found = [l.split(":", 1)[1].strip()[:120] for l in text.splitlines()
             if l.strip().upper().startswith("UNSUPPORTED:")]
    if found:
        return found[:8]
    return [] if text.upper().rstrip(".") == "CLEAN" else None


async def sceptic_check(llm, model: str, body: str, evidence: str) -> list[str] | None:
    """A second model's objections to the report. None means it couldn't judge."""
    from gateway.agent_loop import LLMRequest
    reply = await llm(LLMRequest(
        model=model,
        messages=[{"role": "system", "content": _SCEPTIC_PROMPT},
                  {"role": "user", "content": f"EVIDENCE:\n{evidence[-60000:]}\n\n"
                                              f"REPORT:\n{strip_own_section(body)}"}],
        options={"temperature": 0.0, "num_ctx": 32768},
    ))
    return parse_verdict(getattr(reply, "content", "") or "")

