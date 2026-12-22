"""memory_layer/pii.py — pre-write PII scan and redact.

Pure stdlib, no LLM call. Used by:

  - write_gate (gate every markdown write)
  - recall (re-scan the rendered prompt block before injecting it)
  - pre-commit hook (block commits that contain PII)
  - migrate (redact historical data being pulled in)

Contract
--------
``scan(text, *, extra_blocked_names=()) -> ScanResult`` returns:

    ScanResult(clean: bool, spans: list[PIISpan])

A span is (kind, start, end, value). The index is into the *original* text
(useful for tests and highlight rendering). ``redact(text, scan_result)``
replaces every span with a kind-appropriate marker of equal length so
layout/line counts are preserved.

Allowed names (configurable, defaults to owner plus GUEST_NAME) are *not* blocked
even if they look like a name match — they're the operator's whitelisted
identities. Everything else that matches the name regex is blocked.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


# ---------------------------------------------------------------------------
# public types
# ---------------------------------------------------------------------------

class PIIKind(str, Enum):
    EMAIL = "email"
    PHONE = "phone"
    NAME = "name"


@dataclass(frozen=True)
class PIISpan:
    kind: PIIKind
    start: int
    end: int
    value: str


@dataclass
class ScanResult:
    clean: bool
    spans: list[PIISpan] = field(default_factory=list)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

#: Lowercase first names the operator allows in memory writes. Anything
#: else that looks like a name is treated as third-party PII and blocked.
ALLOWED_NAMES: frozenset[str] = frozenset(
    {"owner", (os.environ.get("GUEST_NAME", "").strip() or "Sam").lower()})

#: Literal values belonging to the OWNER, which must never block his own
#: memory write or backup. This guard exists to protect *other people's*
#: PII — the same reason ALLOWED_NAMES exists. Owner's own address inside
#: Owner's own private memory repo is not a leak, but it was hard-blocking
#: every archive commit, so the backup silently stopped for 44 days
#: (last archive 2026-06-21, found 2026-08-04).
#:
#: Matched case-insensitively against the WHOLE matched span, so it only
#: ever suppresses an exact value — it cannot widen what counts as PII for
#: anyone else. Extend at runtime with ZARA_PII_ALLOW (comma-separated).
_ALLOWED_VALUES_DEFAULT: frozenset[str] = frozenset({
    "owner@mail.test",
    # This Pi's own Tailscale address (verified with `tailscale ip -4`).
    # It is not a phone number — the phone matcher's "digit groups with a
    # separator" rule matches long IPv4s. That regex bug is KNOWN AND
    # DELIBERATELY UNFIXED (Owner's call, 2026-08-04); this entry unblocks
    # the archive without touching detection. Shorter IPs (192.168.0.2,
    # 8.8.8.8) never tripped it — too few digits. If another long IP shows
    # up in memory it will block the archive again; fix the regex then.
    "100.64.0.2",
})


def _allowed_values() -> frozenset[str]:
    """Owner-owned literals that never count as PII. Read at call time so
    ZARA_PII_ALLOW can be changed without a restart."""
    extra = os.environ.get("ZARA_PII_ALLOW", "")
    return _ALLOWED_VALUES_DEFAULT | frozenset(
        v.strip().lower() for v in extra.split(",") if v.strip())

#: Redaction markers by kind. Lengths are chosen so a single-character
#: width is preserved when the original is also short.
_MARKERS: dict[PIIKind, str] = {
    PIIKind.EMAIL: "<email>",
    PIIKind.PHONE: "<phone>",
    PIIKind.NAME:  "<name>",
}


# ---------------------------------------------------------------------------
# patterns
# ---------------------------------------------------------------------------

# Email: conservative — local@domain.tld, no quotes, no IP-literal.
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b"
)

# Phone: two complementary patterns, both run on the text, results
# merged and de-duplicated. A match is accepted only if it contains
# 7-15 digits total (E.164 max). This catches US, intl, and the more
# exotic 2+4+4 / 5+5 shapes without flagging dates or prices.
#
# US/CA: optional +country, optional (area), 3+3+3 with optional 4th group.
_PHONE_US_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])              # not preceded by alphanumeric
    (?:\+\d{1,3}[\s\-\.]?)?       # optional +CC
    \(?\d{3}\)?                   # 3 digits, optional parens
    [\s\-\.]?\d{3,4}              # sep + 3-4 digits
    [\s\-\.]?\d{3,4}              # sep + 3-4 digits
    (?:[\s\-\.]?\d{1,4})?         # optional 4th group
    (?:\s?(?:ext|x|extension)\.?\s?\d{1,5})?  # optional ext
    """,
    re.VERBOSE,
)

# Intl: required +country code, then 2-5 digit groups separated by
# whitespace, dash, or dot. Matches +44 20 7946 0958, +91 98765 43210, etc.
_PHONE_INTL_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])
    \+\d{1,3}[\s\-\.]?
    \d{2,5}
    (?:[\s\-\.]?\d{2,5}){1,3}    # 1-3 more groups
    (?:\s?(?:ext|x|extension)\.?\s?\d{1,5})?
    """,
    re.VERBOSE,
)

# Names: a small built-in first-name list. We only block names from the
# list — unknown words are *not* flagged, since common nouns like "table"
# or "Jordan" (the country) are not PII. Operators can extend via
# ``extra_blocked_names``. The match is whole-word, case-insensitive.

# Generic first-name detection was removed: single first names ("mark",
# "li", "grace", "frank", "victor", "raj"…) collide with ordinary English
# words and proper nouns, so a static list flags nearly every message —
# a false-positive storm that made the PII gate fire constantly.
#
# Email and phone numbers ARE reliably detectable and stay gated.  To
# block specific *people's* names, the operator passes them explicitly
# via ``extra_blocked_names`` (real contacts), which are matched
# whole-word — no guessing.
_BUILTIN_BLOCKED_NAMES: tuple[str, ...] = ()


def _build_name_pattern(extra: Iterable[str]) -> re.Pattern[str]:
    names = set(n.lower() for n in _BUILTIN_BLOCKED_NAMES)
    names.update(n.lower() for n in extra)
    # subtract allowed names
    names -= ALLOWED_NAMES
    if not names:
        # match-nothing pattern; \b\ba\bx\b still anchors even on a\nb
        return re.compile(r"(?!)")
    # longest-first so "michael" beats "mike" if both present
    alts = sorted(names, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in alts) + r")\b",
                      re.IGNORECASE)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def scan(text: str, *, extra_blocked_names: Iterable[str] = ()) -> ScanResult:
    """Scan ``text`` for PII and return a ``ScanResult``.

    Order of matches is deterministic: email first, then phone, then names.
    Spans are returned sorted by start position.
    """
    if not text:
        return ScanResult(clean=True)

    spans: list[PIISpan] = []
    for m in _EMAIL_RE.finditer(text):
        spans.append(PIISpan(PIIKind.EMAIL, m.start(), m.end(), m.group(0)))

    # phones: try US pattern, then intl; accept a match with 7-15 digits
    # that actually looks like a phone. The US pattern's separators are all
    # optional, so it matched ANY bare 9-11 digit run — flagging telegram
    # chat_ids (123456789), sequence junk (123456789) and timestamps as
    # "phones", which blocked ALL memory archiving. Require real phone
    # STRUCTURE (a +country prefix, parens, or a separator between digit
    # groups), and reject matches that bled into a date (a 19xx/20xx year,
    # e.g. "124567 2026-06"). Formatted phones + emails are still caught.
    for pattern in (_PHONE_US_RE, _PHONE_INTL_RE):
        for m in pattern.finditer(text):
            value = m.group(0)
            digit_count = sum(c.isdigit() for c in value)
            if not (7 <= digit_count <= 15):
                continue
            has_structure = ("+" in value or "(" in value
                             or re.search(r"\d[\s\-.]\d", value))
            if not has_structure:
                continue
            if re.search(r"\b(?:19|20)\d{2}\b", value):  # date bleed
                continue
            spans.append(PIISpan(PIIKind.PHONE, m.start(), m.end(), value))

    name_re = _build_name_pattern(extra_blocked_names)
    for m in name_re.finditer(text):
        spans.append(PIISpan(PIIKind.NAME, m.start(), m.end(), m.group(0)))

    # de-dupe by (start,end) — different patterns can hit the same span
    allowed = _allowed_values()
    seen: set[tuple[int, int]] = set()
    deduped: list[PIISpan] = []
    for s in sorted(spans, key=lambda x: (x.start, x.end)):
        key = (s.start, s.end)
        if key in seen:
            continue
        # owner's own literals never count as PII (see _ALLOWED_VALUES_DEFAULT).
        # Exact whole-span match only, so this can never soften detection of
        # anyone else's email or phone.
        if s.value.strip().lower() in allowed:
            continue
        seen.add(key)
        deduped.append(s)

    return ScanResult(clean=not deduped, spans=deduped)


def redact(text: str, result: ScanResult) -> str:
    """Replace each span with a kind marker. Preserves total length so
    line counts and column positions of surrounding text don't shift.

    For a span of length ``L`` and marker ``"<email>"`` (7 chars) we use
    ``"<email>"`` + trailing dots to reach length ``L`` if the original
    is longer, or truncate the marker to length ``L`` if the original is
    shorter (so the output is never longer than the input).
    """
    if result.clean or not result.spans:
        return text

    out = text
    # iterate right-to-left so earlier indices stay valid after splicing
    for span in sorted(result.spans, key=lambda s: s.start, reverse=True):
        marker = _MARKERS[span.kind]
        original_len = span.end - span.start
        if original_len <= len(marker):
            replacement = marker[:original_len]
        else:
            # pad with the last char (period is safe for emails/names/phones)
            replacement = marker + "." * (original_len - len(marker))
        out = out[:span.start] + replacement + out[span.end:]
    return out


def is_clean(text: str, *, extra_blocked_names: Iterable[str] = ()) -> bool:
    """Convenience: True iff ``scan(text)`` finds nothing."""
    return scan(text, extra_blocked_names=extra_blocked_names).clean
