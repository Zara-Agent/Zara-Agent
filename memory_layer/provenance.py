"""memory_layer/provenance.py — where a memory came from.

Zara's turns record a ``role`` (user | assistant) and nothing else. That is
not enough to reason about trust, because "assistant" is currently three
very different things wearing one label:

  - something Zara actually said;
  - a sub-agent's report (agents/subagent_base.py:480, gateway.py:1100),
    written as role="assistant" — and Rhea/Zoya output routinely embeds
    scraped web pages, MangaDex responses and search results verbatim;
  - a proactive/system-generated line (briefings, sentinel relays).

Everything written to memory is a privileged input on the next turn: it is
rehydrated into the prompt and read as established context. So an attacker
who lands text in a tool result gets it replayed to the model later, with
the authority of Zara's own voice, and it survives a context reset because
the memory does. That is OWASP ASI06 / MITRE ATLAS AML.T0080.

This module adds the missing axis. It is deliberately only the *labelling*
layer — no policy, no blocking, no detectors. Provenance has to exist and
be trustworthy before anything can act on it.

Classes match OWASP Agent Memory Guard's ``SourceClass`` so a policy layer
can be adopted later without re-labelling the corpus:

    USER_INPUT      Owner typed it.
    AGENT_AUTHORED  Zara's own generated words.
    EXTERNAL_TOOL   Content that entered via a tool: web scrape, search,
                    API, file, or a SUB-AGENT report (which is external
                    content wearing an agent's voice).
    SYSTEM          Machinery: briefings, sentinel relays, cron output.

UNKNOWN is a fifth, non-OWASP value for the turns written before
this existed. It is not a synonym for SYSTEM and must never be treated as
trusted — it means "we genuinely do not know", and back-filling a guess
would be inventing evidence.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional


class SourceClass(str, Enum):
    """Provenance of a stored memory. ``str`` mixin so it round-trips
    through sqlite and JSON as its plain value."""

    USER_INPUT = "user_input"
    AGENT_AUTHORED = "agent_authored"
    EXTERNAL_TOOL = "external_tool"
    SYSTEM = "system"
    UNKNOWN = "unknown"

    @property
    def is_trusted(self) -> bool:
        """Whether content of this class may be read as established fact.

        EXTERNAL_TOOL is untrusted by definition — it is the injection
        surface. UNKNOWN is untrusted because we cannot show otherwise;
        that is the honest reading of a null column, and it keeps the
        pre-provenance backlog from silently counting as safe.
        """
        return self in (SourceClass.USER_INPUT,
                        SourceClass.AGENT_AUTHORED,
                        SourceClass.SYSTEM)


#: Every value sqlite may hold, for the CHECK-style validation below.
VALID = frozenset(sc.value for sc in SourceClass)


def coerce(value: Optional[object]) -> SourceClass:
    """Read a source_class off a DB row or an argument, permissively.

    Anything unrecognised — NULL, empty, a typo, a value from a future
    schema — becomes UNKNOWN rather than raising. A memory read must never
    fail because of a provenance label, and a label we cannot parse is
    exactly the thing we must not treat as trusted.
    """
    if isinstance(value, SourceClass):
        return value
    if value is None:
        return SourceClass.UNKNOWN
    try:
        return SourceClass(str(value).strip().lower())
    except ValueError:
        return SourceClass.UNKNOWN


def for_role(role: str) -> SourceClass:
    """Fallback used only when a caller supplies no source_class.

    Maps user -> USER_INPUT and assistant -> AGENT_AUTHORED, which is the
    *optimistic* reading: it is right for a plain chat turn and wrong for
    a sub-agent report. Call sites that know better must say so
    explicitly; this exists so an unconverted caller degrades to today's
    behaviour instead of poisoning the column with a confident lie.
    """
    r = (role or "").strip().lower()
    if r == "user":
        return SourceClass.USER_INPUT
    if r == "assistant":
        return SourceClass.AGENT_AUTHORED
    return SourceClass.UNKNOWN


#: Rendered in the recall block so the model can see what it is reading.
#:
#: EXTERNAL_TOOL only. UNKNOWN is untrusted (see is_trusted) but is NOT
#: rendered, because nearly all of the turns written before this existed
#: are UNKNOWN — a marker that fires on ~99.5% of recalled lines carries no
#: information and actively costs us: it burns ~20 tokens a turn and trains
#: the model to skip past provenance markers entirely, so the one marker
#: that matters stops landing. Measured 2026-08-18; the backlog ages out on
#: its own as new writes carry real classes.
#:
#: The asymmetry is deliberate. Policy code must treat UNKNOWN as untrusted;
#: the PROMPT should only be interrupted for something it can act on.
_LABELS = {
    SourceClass.EXTERNAL_TOOL: "via tool/sub-agent, unverified",
}


def label(sc: SourceClass) -> str:
    """Short human-readable marker, or "" for trusted first-party classes."""
    return _LABELS.get(sc, "")
