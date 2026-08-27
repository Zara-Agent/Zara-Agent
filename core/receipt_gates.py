"""Gates A + B — inline pre-send anti-hallucination gates on Zara's OWN turns.

Gate C (``core.receipts`` + ``cron.receipts_closer``) covers delegated work.
These two gates cover Zara's replies to Owner directly: they stop her
shipping a factual claim she didn't check (``154 skills`` when the real
count is 45; ``31°`` with no weather call; ``I sent it`` with no send tool).

Both run on the gateway's ``TurnResult.tool_calls`` receipt stream — the
SAME stream Gate C uses — and both are deterministic: no LLM judges the
LLM. Extraction is the one heuristic (it errs toward FEWER claims, which
is safe — a missed claim is never stripped). The verdict is
substring/number/enum match.

  Gate A (tool-call gate): the turn matched a verifiable-intent allowlist
    AND zero ok tool calls ran → she answered a factual question without
    checking. v1 does NOT bounce-re-run (risky in the streamed path; the
    spec §10.3 recommends strip+flag first). Instead Gate B strips the
    unsupported claims, a hedge is appended, and a self-claim row is
    written for audit. The closer handles out-of-band retry for delegated
    work; self-claims are flagged, not auto-retried.

  Gate B (receipt-diff): each verifiable claim in the reply must trace to
    a tool result from THIS turn. Unsupported claims are redacted
    (value → ``[?]``) and a clearly-bracketed warning is appended — the
    same idiom ``_build_reply`` already uses for failed tool sends.

Kill switches: ``ZARA_RECEIPT_GATE=0`` disables A+B. ``ZARA_RECEIPT_STRIP=0``
→ audit mode (write the ledger row + log, but don't redact/warn).

See ~/docs/superpowers/specs/2026-08-27-zara-receipt-gates-spec.md §4,§5.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Gate A — verifiable-intent allowlist
# --------------------------------------------------------------------------- #
# (intent_regex, expected_tools). Derived from the live skill registry's
# verifiable skills (weather/news/define/wiki/crypto/jobs/list_skills...).
# A turn matching one of these SHOULD have called the named tool. Chat,
# opinions, greetings, media reactions never match → untouched.

ALLOWLIST: List[Tuple[re.Pattern, List[str]]] = [
    (re.compile(r"\b(weather|temperature|temp(erature)?|how (hot|cold)|गर्मी|ठंड)\b", re.I), ["weather"]),
    (re.compile(r"\b(news|headlines|समाचार|what.*happening)\b", re.I), ["news_api", "hn", "space_news"]),
    (re.compile(r"\b(define|meaning of|मतलब|अर्थ)\b", re.I), ["define"]),
    (re.compile(r"\b(wiki|who is|what is|कौन है|क्या है|tell me about)\b", re.I), ["wiki", "anime_lookup"]),
    (re.compile(r"\b(price|btc|bitcoin|ethereum|crypto|दाम|कीमत|inr|usd|₹)\b", re.I), ["crypto", "fx"]),
    (re.compile(r"\b(jobs?|नौकरी|internship|opening)\b", re.I), ["jobs_remote"]),
    (re.compile(r"\b(how many (skills?|tools?|agents?|commands?))\b", re.I), ["list_skills"]),
    (re.compile(r"\b(list (your|the) (skills?|tools?|agents?))\b", re.I), ["list_skills"]),
    (re.compile(r"\b(what can you (do|help)|your (skills?|tools?|capabilities))\b", re.I), ["list_skills"]),
    (re.compile(r"\b(anime|manga|manhwa|character)\b", re.I), ["anime_search", "anime_lookup"]),
]

_ERR_TOKENS = ("❌", "[error]", "Traceback", "traceback")


def verifiable_intent(text: str) -> Optional[List[str]]:
    """Return the list of expected tool names if the turn text matches a
    verifiable intent, else None. None = not a verifiable turn → gates
    leave it alone."""
    if not text:
        return None
    for pat, tools in ALLOWLIST:
        if pat.search(text):
            return tools
    return None


def count_ok_tool_calls(tool_calls: List[Dict[str, Any]]) -> int:
    return sum(1 for tc in tool_calls if tc.get("status") == "ok")


def gate_a_triggers(text: str, tool_calls: List[Dict[str, Any]]) -> bool:
    """True if the turn was a verifiable question AND she called no ok tool
    — i.e. she's about to answer a factual question without checking."""
    return verifiable_intent(text) is not None and count_ok_tool_calls(tool_calls) == 0

def gate_a_bounce_should_fire(text: str, reply: str, tool_calls: List[Dict[str, Any]]) -> bool:
    """True when a Gate A bounce-re-run is worth doing (spec §4): the
    turn was a verifiable question, she called no ok tool, AND her reply
    actually contains a verifiable claim Gate B would strip (a count / a
    number+unit / a first-person past action). This narrows the bounce to
    the real fabrication case ("154 skills" / "31°" with no tool) and
    avoids wasting a re-run on "what is your name" -> "I'm Zara"
    (verifiable intent, but no strip-worthy claim -> no bounce). Bounce
    cap (=1) is enforced by the caller (gateway.handle_user_message)."""
    if not gate_a_triggers(text, tool_calls):
        return False
    return bool(extract_verifiable_claims(reply or ""))


# --------------------------------------------------------------------------- #
# Gate B — claim extraction
# --------------------------------------------------------------------------- #
# Errs toward FEWER claims: only patterns with high precision (a number +
# a self-state noun, a number + a unit, an explicit first-person past
# action verb). Opinions, greetings, "hi", "lol", media reactions extract
# nothing → never stripped.

_COUNT_RE = re.compile(r"\b(\d+)\s+(skills?|tools?|agents?|commands?)\b", re.I)
_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s?°", re.I)
_MONEY_RE = re.compile(r"(?:\$|₹|rs\.?)\s?(\d+(?:\.\d+)?)", re.I)
_CRYPTO_RE = re.compile(r"\b(\d{2,})\s?(btc|usd|inr|rs|₹|eth|sol)\b", re.I)
_ACTION_RE = re.compile(
    r"\bI(?:'ve| have)?\s+(sent|saved|posted|wrote|updated|fixed|downloaded|emailed|created|added|published)\b",
    re.I)

# past-action verb → tool name prefix that should have an ok call
_VERB_TOOLS = {
    "sent": ["send_message", "send_email", "deliver", "share_file"],
    "emailed": ["send_email"],
    "saved": ["save_to_inbox", "youtube_download", "download", "save_video"],
    "downloaded": ["youtube_download", "download"],
    "posted": ["publish_directory", "create_repo", "send_message"],
    "wrote": ["write_file", "draft_page", "append_to_page"],
    "updated": ["write_file", "append_to_page", "commit_and_push"],
    "fixed": ["run_command", "write_file"],
    "created": ["create_repo", "draft_page", "create_skill", "write_file"],
    "added": ["add_intention", "append_to_page", "add_task"],
    "published": ["publish_directory", "create_repo"],
}


def extract_verifiable_claims(reply: str) -> List[Dict[str, Any]]:
    """Return verifiable claims found in the reply. Each claim dict:
    {"text", "span": (start,end), "evidence": {...}}. Safe-by-default:
    misses > false-claims-extracted."""
    claims: List[Dict[str, Any]] = []
    if not reply:
        return claims
    seen_spans = set()

    def _add(m: re.Match, evidence: Dict[str, Any]):
        span = (m.start(), m.end())
        # don't double-count overlapping matches
        if any(s <= span[0] < e or s < span[1] <= e for s, e in seen_spans):
            return
        seen_spans.add(span)
        claims.append({"text": m.group(0), "span": span, "evidence": evidence})

    for m in _COUNT_RE.finditer(reply):
        _add(m, {"type": "count_from_tool", "tool": "list_skills",
                 "equals": int(m.group(1))})
    for m in _TEMP_RE.finditer(reply):
        _add(m, {"type": "value_in_tool_result", "tool": None,
                 "value": m.group(1), "numeric": True})
    for m in _MONEY_RE.finditer(reply):
        _add(m, {"type": "value_in_tool_result", "tool": None,
                 "value": m.group(1), "numeric": True})
    for m in _CRYPTO_RE.finditer(reply):
        _add(m, {"type": "value_in_tool_result", "tool": None,
                 "value": m.group(1), "numeric": True})
    for m in _ACTION_RE.finditer(reply):
        verb = m.group(1).lower()
        _add(m, {"type": "tool_ok", "name": None,
                 "verb": verb, "tools": _VERB_TOOLS.get(verb, [])})
    return claims


# --------------------------------------------------------------------------- #
# Gate B — match(claim, receipts) — deterministic verdict
# --------------------------------------------------------------------------- #

def _receipts_ok(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [tc for tc in tool_calls if tc.get("status") == "ok"]


def _result_str(tc: Dict[str, Any]) -> str:
    r = tc.get("result")
    if r is None:
        return ""
    return r if isinstance(r, str) else repr(r)


def match(claim: Dict[str, Any], tool_calls: List[Dict[str, Any]]) -> bool:
    """True if the claim is supported by an ok tool receipt this turn."""
    ev = claim.get("evidence", {})
    t = ev.get("type")
    oks = _receipts_ok(tool_calls)
    if t == "value_in_tool_result":
        return _match_value(ev, oks)
    if t == "count_from_tool":
        return _match_count(ev, oks)
    if t == "tool_ok":
        return _match_tool_ok(ev, oks)
    if t == "all_tools_ok":
        return bool(oks) and all(tc.get("status") == "ok" for tc in tool_calls) \
            and not any(tok in _result_str(tc) for tc in tool_calls for tok in _ERR_TOKENS)
    if t == "git_commit":
        return False  # deferred to the closer
    return False  # unknown type → never auto-verify


def _match_value(ev: Dict[str, Any], oks: List[Dict[str, Any]]) -> bool:
    val = str(ev.get("value", ""))
    expected_tool = ev.get("tool")
    numeric = ev.get("numeric", False)
    for tc in oks:
        if expected_tool and tc.get("name") != expected_tool:
            continue
        res = _result_str(tc)
        if not res:
            continue
        if numeric:
            try:
                claim_n = float(val)
                # any number in the result within tolerance
                for tok in re.findall(r"-?\d+(?:\.\d+)?", res):
                    if abs(float(tok) - claim_n) < 0.01:
                        return True
            except ValueError:
                pass
        if val in res:
            return True
    return False


def _match_count(ev: Dict[str, Any], oks: List[Dict[str, Any]]) -> bool:
    equals = ev.get("equals")
    expected_tool = ev.get("tool")
    for tc in oks:
        if expected_tool and tc.get("name") != expected_tool:
            continue
        res = _result_str(tc)
        if not res:
            continue
        # the result must contain the exact count as a standalone token
        if re.search(rf"\b{re.escape(str(equals))}\b", res):
            return True
    return False


def _match_tool_ok(ev: Dict[str, Any], oks: List[Dict[str, Any]]) -> bool:
    name = ev.get("name")
    contains = ev.get("result_contains")
    tools = ev.get("tools") or ([name] if name else [])
    for tc in oks:
        tn = tc.get("name", "")
        if tools and not any(tn == t or tn.startswith(t.rstrip("*")) for t in tools if t):
            continue
        res = _result_str(tc)
        if contains and contains.lower() not in res.lower():
            continue
        # no error tokens in this receipt's result
        if any(tok in res for tok in _ERR_TOKENS):
            continue
        return True
    return False


# --------------------------------------------------------------------------- #
# Gate B — apply: redact unsupported claims + append a warning
# --------------------------------------------------------------------------- #

def _redact_claim(reply: str, claim: Dict[str, Any]) -> str:
    """Redact the unsupported claim's value to [?]. Only touches the digit
    span — keeps the sentence grammatical, removes the false specificity."""
    ev = claim["evidence"]
    s, e = claim["span"]
    frag = reply[s:e]
    t = ev.get("type")
    if t in ("count_from_tool", "value_in_tool_result"):
        # replace the leading number with [?]
        redacted = re.sub(r"^-?\d+(?:\.\d+)?", "[?]", frag, count=1)
        if redacted == frag:
            redacted = re.sub(r"\d+(?:\.\d+)?", "[?]", frag, count=1)
        return reply[:s] + redacted + reply[e:]
    # past-action: leave the sentence; the warning note covers it
    return reply


def apply_inline_gate(text: str, reply: str, tool_calls: List[Dict[str, Any]],
                      *, strip: bool = True) -> Tuple[str, List[Dict[str, Any]]]:
    """Run Gate A + B on a finished reply. Returns (new_reply, claim_records).

    claim_records: [{"text", "evidence", "matched": bool}] for the ledger
    (kind='self'). Only unsupported claims are recorded (matched ones need
    no audit row). When Gate A triggers and no claim was extractable, a
    hedge is appended so a prose factual answer without a tool still gets
    flagged.
    """
    if not reply:
        return reply, []
    claims = extract_verifiable_claims(reply)
    records: List[Dict[str, Any]] = []
    unsupported = 0
    for c in claims:
        ok = match(c, tool_calls)
        if not ok:
            unsupported += 1
            records.append({"text": c["text"], "evidence": c["evidence"], "matched": False})
            if strip:
                reply = _redact_claim(reply, c)

    a_triggers = gate_a_triggers(text, tool_calls)
    # Gate A hedge: she answered a verifiable question with no tool call.
    # If extraction caught nothing (prose answer), still flag it.
    if strip and a_triggers and unsupported == 0 and not claims:
        reply = reply.rstrip() + (
            "\n\n---\n⚠️ _Heads up — I answered that without actually "
            "checking a tool. Don't trust the specifics here._")

    if strip and unsupported > 0:
        reply = reply.rstrip() + (
            f"\n\n---\n⚠️ **Heads up — {unsupported} specific claim(s) above "
            f"weren't backed by a tool result this turn** (marked [?]). "
            f"Don't trust them until I verify.")

    return reply, records