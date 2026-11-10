"""
parse — extract tool calls from raw model output.

The model is supposed to emit <tool_call>{...}</tool_call>.  In practice we
get three flavors of almost-right output:

  1. Hermes <tool_call>{...}</tool_call>         — canonical
  2. JSON-in-a-fence:
        ```json
        {"name": "...", "arguments": {...}}
        ```
  3. Bare JSON, no fence, no tags             — only valid when there's
                                                exactly one top-level object

parse(raw) returns a ParseResult with:
  .calls         list[ToolCall]   — empty if nothing was parseable
  .raw           the input string (echoed back for logging)
  .unparsed      any leftover text that wasn't part of a call

It does NOT raise on bad JSON — bad calls go in `.calls` with `ok=False`
so the caller can log and reprompt with one error_reprompt_message.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw: str = ""            # the original substring that produced this call
    ok: bool = True          # False if JSON parsed but shape was wrong
    error: str | None = None


@dataclass
class ParseResult:
    calls: list[ToolCall] = field(default_factory=list)
    raw: str = ""
    unparsed: str = ""

    def __bool__(self) -> bool:
        return bool(self.calls)


# ---------------------------------------------------------------------------
# Stripping helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(
    r"```(?:json|JSON|javascript|js)?\s*\n?(.*?)\n?```",
    flags=re.DOTALL,
)
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    flags=re.DOTALL,
)


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove character ranges from text.  Spans must be sorted, non-overlapping."""
    out: list[str] = []
    cur = 0
    for start, end in spans:
        if start > cur:
            out.append(text[cur:start])
        cur = end
    if cur < len(text):
        out.append(text[cur:])
    return "".join(out)


def _spans_of_matches(text: str, matches: list[re.Match]) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in matches]


# ---------------------------------------------------------------------------
# Per-format parsers
# ---------------------------------------------------------------------------

# Keys different model families use for the tool name and the args dict.
_NAME_KEYS = ("name", "tool", "tool_name", "function_name", "recipient_name")
_ARG_KEYS = ("arguments", "parameters", "args", "params", "arguments_json")

# A tool name is always a bare identifier. Anything after it is the model
# having welded the arguments onto the name.
_IDENT_RX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Salvage "key": value pairs out of a broken tail.
_KV_RX = re.compile(
    r'"(\w+)"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null)')
# Last-resort: a final "key":"value with no closing quote, which is how the
# weld usually ends because the name string was truncated there.
_UNTERMINATED_KV_RX = re.compile(r'"(\w+)"\s*:\s*"([^"]*)$')


def _split_welded_name(name: str) -> tuple[str, dict | None]:
    """Split a corrupted tool name into (clean_name, recovered_args).

    Distinct from the glm-5.2 case handled below, where the name is a whole
    JSON blob starting with '{'. Here the name STARTS valid and then runs on:

        'list_directory\\n{"path": "."}'
        'read_file","path":"zz_test_duration.py'

    Both were seen live from glm-5.2 during a coder run (2026-08-05) and each
    came back as `unknown tool: ...`, burning a verify round. Returns the
    leading identifier plus whatever arguments can be recovered from the
    tail (None if nothing usable), so a welded call still executes.
    """
    stripped = (name or "").strip()
    m = _IDENT_RX.match(stripped)
    if not m:
        return name, None
    clean = m.group(0)
    if clean == stripped:
        return clean, None            # already fine, nothing welded on
    tail = stripped[m.end():]

    # a complete JSON object in the tail is the best case
    start, end = tail.find("{"), tail.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(tail[start:end + 1], strict=False)
            if isinstance(obj, dict):
                return clean, obj
        except Exception:
            pass

    # otherwise scrape whatever "key": value pairs survived
    out: dict[str, Any] = {}
    for k, v in _KV_RX.findall(tail):
        try:
            out[k] = json.loads(v, strict=False)
        except Exception:
            out[k] = v.strip('"')
    # The last value is often left unterminated, because the weld happened
    # where the name string itself was cut off:
    #   'read_file","path":"zz_test_duration.py'   <- no closing quote
    # _KV_RX needs a closing quote, so that final pair would be lost.
    if not out:
        m2 = _UNTERMINATED_KV_RX.search(tail)
        if m2:
            out[m2.group(1)] = m2.group(2)
    return clean, (out or None)


def _coerce_args(args: Any) -> tuple[dict, str | None]:
    """Normalize an `arguments` value into a dict.

    Handles the three shapes models actually emit:
      - a real object  → returned as-is
      - a JSON *string* (OpenAI native: "arguments": "{\\"x\\": 1}") → parsed
      - None / missing  → {}
    Returns (args_dict, error_or_None).
    """
    if args is None:
        return {}, None
    if isinstance(args, dict):
        return args, None
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return {}, None
        try:
            parsed = json.loads(s, strict=False)
        except json.JSONDecodeError:
            # Non-JSON string arg — keep it under a generic key rather
            # than dropping it, so a single-string tool still works.
            return {"input": args}, None
        if isinstance(parsed, dict):
            return parsed, None
        return {"input": parsed}, None
    return {}, f"'arguments' must be an object or JSON string, got {type(args).__name__}"


def _unwrap_call_dict(obj: dict) -> dict:
    """Peel OpenAI-style wrappers down to the dict that holds name+args.

      {"type": "function", "function": {"name": ..., "arguments": ...}}
      {"function": {...}}
    both unwrap to the inner {"name": ..., "arguments": ...}.
    """
    seen = 0
    while isinstance(obj, dict) and "function" in obj and isinstance(obj["function"], dict) and seen < 4:
        obj = obj["function"]
        seen += 1
    return obj


def _call_from_dict(obj: Any, raw: str, _depth: int = 0) -> ToolCall | None:
    """Normalize any single tool-call dict (across model families) into a
    ToolCall.  Returns None only when `obj` clearly isn't a call at all."""
    if not isinstance(obj, dict):
        return None
    obj = _unwrap_call_dict(obj)
    name = None
    for k in _NAME_KEYS:
        v = obj.get(k)
        if isinstance(v, str) and v:
            name = v
            break
    if not name:
        return None  # not a tool call — let the caller treat as prose/data

    # glm-5.2 stringifies the WHOLE call into the name field:
    #   {"name": "{\"name\": \"web_search\", \"arguments\": {...}}"}
    # Left alone, `name` becomes that entire blob and every call comes back
    # as `unknown tool: {"name": "web_search", ...}` — which is exactly what
    # made glm look like it could not call tools at all (24/25 "failures" on
    # 2026-07-30 that were really this one parse bug). Unwrap one level.
    # Depth-capped so a pathologically nested payload can't recurse away.
    if _depth < 3 and name.lstrip().startswith("{"):
        try:
            inner = json.loads(name, strict=False)
        except Exception:
            inner = None
        if isinstance(inner, dict):
            nested = _call_from_dict(inner, raw, _depth + 1)
            if nested is not None:
                return nested
    raw_args: Any = {}
    for k in _ARG_KEYS:
        if k in obj and obj[k] is not None:
            raw_args = obj[k]
            break

    # The name may have the arguments welded onto it (see _split_welded_name).
    # Recovered args only fill in when the call carried none of its own — an
    # explicit arguments field always wins.
    clean_name, welded_args = _split_welded_name(name)
    if clean_name != name:
        name = clean_name
        if welded_args and not raw_args:
            raw_args = welded_args

    args, err = _coerce_args(raw_args)
    if err:
        return ToolCall(name=name, arguments={}, raw=raw, ok=False, error=err)
    return ToolCall(name=name, arguments=args, raw=raw, ok=True)


def _calls_from_obj(obj: Any, raw: str) -> list[ToolCall]:
    """Turn a parsed JSON value into zero or more ToolCalls.  Handles a
    single call dict, a list of call dicts, and the {"tool_calls": [...]}
    / {"tool_call": {...}} envelopes some models wrap output in."""
    out: list[ToolCall] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("tool_calls"), list):
            for item in obj["tool_calls"]:
                c = _call_from_dict(item, raw)
                if c is not None:
                    out.append(c)
            if out:
                return out
        if isinstance(obj.get("tool_call"), dict):
            c = _call_from_dict(obj["tool_call"], raw)
            if c is not None:
                return [c]
        c = _call_from_dict(obj, raw)
        if c is not None:
            out.append(c)
    elif isinstance(obj, list):
        for item in obj:
            c = _call_from_dict(item, raw)
            if c is not None:
                out.append(c)
    return out


def _try_parse_call_body(body: str) -> ToolCall | None:
    """A `body` is the text inside a <tool_call>...</tool_call>.  Try to
    interpret it as one tool call (any of the supported shapes)."""
    body = body.strip()
    if not body:
        return None
    # The body might be wrapped in ```json ... ``` — strip fences if present.
    fence_match = _FENCE_RE.fullmatch(body)
    if fence_match:
        body = fence_match.group(1).strip()

    try:
        obj = json.loads(body, strict=False)
    except json.JSONDecodeError as e:
        # "Extra data": a well-formed call followed by junk (a stray brace, a
        # second object, a sentence). Keep the first object instead of
        # failing the whole call.
        obj = None
        if body[:1] in "{[":
            try:
                obj, _end = json.JSONDecoder(strict=False).raw_decode(body)
            except json.JSONDecodeError:
                obj = None
        if obj is None:
            return ToolCall(name="", arguments={}, raw=body, ok=False, error=f"invalid JSON: {e}")

    calls = _calls_from_obj(obj, body)
    if not calls:
        return ToolCall(name="", arguments={}, raw=body, ok=False, error="missing tool name")
    # A single <tool_call> body normally holds one call; if it held an
    # array we return the first and rely on the multi-call paths for the
    # rest.  (Hermes blocks are one-call-per-block by spec.)
    return calls[0]


def _try_parse_hermes_body(text: str, calls: list[ToolCall]) -> str:
    """Pull <tool_call>...</tool_call> blocks out of `text`.  Appends to `calls`.
    Returns the text with those spans removed."""
    matches = list(_TOOL_CALL_RE.finditer(text))
    for m in matches:
        call = _try_parse_call_body(m.group(1))
        if call is not None:
            calls.append(call)
    return _strip_spans(text, _spans_of_matches(text, matches))


def _try_parse_portable_body(text: str, calls: list[ToolCall]) -> str:
    """Pull ```json {...} ``` fences out of `text`.  Appends to `calls`.
    Returns the text with those spans removed.

    Only accepts fence contents that look like a tool call (must have a
    "name" key plus either "arguments" or "parameters").  This avoids
    treating arbitrary JSON blocks (logs, data dumps) as tool calls.
    """
    matches = list(_FENCE_RE.finditer(text))
    consumed: list = []
    for m in matches:
        body = m.group(1).strip()
        try:
            obj = json.loads(body, strict=False)
        except Exception:
            continue
        # Only treat a fence as a tool call if it normalizes to one —
        # this avoids grabbing arbitrary JSON data dumps as calls.
        found = _calls_from_obj(obj, body)
        good = [c for c in found if c.ok]
        if good:
            calls.extend(good)
            consumed.append(m)
    return _strip_spans(text, _spans_of_matches(text, consumed))


def _try_parse_bare_json(text: str, calls: list[ToolCall]) -> str:
    """Last-ditch: interpret the whole input as a JSON object OR array of
    calls (and the {"tool_calls": [...]} envelope)."""
    stripped = text.strip()
    if not stripped:
        return text
    is_obj = stripped.startswith("{") and stripped.endswith("}")
    is_arr = stripped.startswith("[") and stripped.endswith("]")
    if not (is_obj or is_arr):
        return text
    try:
        obj = json.loads(stripped, strict=False)
    except json.JSONDecodeError:
        return text
    found = [c for c in _calls_from_obj(obj, stripped) if c.ok]
    if found:
        calls.extend(found)
        return ""
    return text


# Llama-3.1/3.2 style:  <|python_tag|>{...json...}<|eom_id|>
# (the trailing tag is optional — some emit just the prefix + JSON).
_PYTHON_TAG_RE = re.compile(
    r"<\|python_tag\|>\s*(.*?)\s*(?:<\|eom_id\|>|<\|eot_id\|>|$)",
    flags=re.DOTALL,
)
# Qwen/Llama function-xml:  <function=name>{...json args...}</function>
_FUNCTION_XML_RE = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>\s*(.*?)\s*</function>",
    flags=re.DOTALL,
)


def _try_parse_python_tag(text: str, calls: list[ToolCall]) -> str:
    """Pull <|python_tag|> ... blocks (Llama tool-call style)."""
    matches = list(_PYTHON_TAG_RE.finditer(text))
    consumed = []
    for m in matches:
        body = m.group(1).strip()
        if not body:
            continue
        try:
            obj = json.loads(body, strict=False)
        except Exception:
            continue
        found = [c for c in _calls_from_obj(obj, body) if c.ok]
        if found:
            calls.extend(found)
            consumed.append(m)
    return _strip_spans(text, _spans_of_matches(text, consumed))


def _try_parse_function_xml(text: str, calls: list[ToolCall]) -> str:
    """Pull <function=name>{json}</function> blocks."""
    matches = list(_FUNCTION_XML_RE.finditer(text))
    consumed = []
    for m in matches:
        name = m.group(1).strip()
        body = (m.group(2) or "").strip()
        args: dict = {}
        if body:
            try:
                parsed = json.loads(body, strict=False)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                args, _ = _coerce_args(parsed)
        calls.append(ToolCall(name=name, arguments=args, raw=m.group(0), ok=True))
        consumed.append(m)
    return _strip_spans(text, _spans_of_matches(text, consumed))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

# --- flat "name {json}" shape ---------------------------------------------
# Some models drop the wrapper entirely and emit the tool name followed by
# its arguments. Seen from nemotron-3-super on 2026-08-16, where it reached
# the user as the literal reply text because nothing parsed it.
_FLAT_CALL_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*)$", re.S)

# An argument-less call: the whole reply is one snake_case identifier. The
# underscore is load-bearing — it keeps "ok" / "haan" / "yes" from being
# read as calls.
_FLAT_BARE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*)\s*$")


def _try_parse_flat_call(text: str, calls: list[ToolCall]) -> str:
    """Last-resort: `name{...}`, `name\n{...}`, or a lone `snake_case` name."""
    m = _FLAT_BARE_RE.match(text or "")
    if m:
        calls.append(ToolCall(name=m.group(1), arguments={}, raw=text))
        return ""

    m = _FLAT_CALL_RE.match(text or "")
    if not m:
        return text
    name, body = m.group(1), m.group(2)
    call = _try_parse_call_body(body)
    if call is not None and call.ok:
        # _try_parse_call_body found a {"name":...} envelope; trust that.
        calls.append(call)
        return ""
    args, err = None, None
    try:
        args = json.loads(body, strict=False)
    except Exception:
        # tolerate trailing prose after the object
        depth, end = 0, None
        for i, ch in enumerate(body):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end:
            try:
                args = json.loads(body[:end], strict=False)
            except Exception:
                args = None
    if not isinstance(args, dict):
        return text
    coerced, err = _coerce_args(args)
    calls.append(ToolCall(name=name, arguments=coerced, raw=text,
                          ok=err is None, error=err))
    return ""


def parse(raw: str) -> ParseResult:
    """Extract tool calls from raw model output.

    Tries formats in this order (first one that yields calls wins — we
    don't mix formats in a single response):
      1. Hermes `<tool_call>` blocks
      2. Llama `<|python_tag|>` blocks
      3. `<function=name>{...}</function>` blocks
      4. JSON-in-fence ```json ... ```
      5. Bare JSON object / array / {"tool_calls": [...]} envelope

    Across all of these, a call dict may use OpenAI shapes too:
    `{"function": {"name", "arguments"}}`, `arguments` as a JSON string,
    or `parameters`/`args` aliases — see `_call_from_dict`.
    """
    if not raw:
        return ParseResult(raw=raw)

    calls: list[ToolCall] = []
    leftover = raw

    for extractor in (
        _try_parse_hermes_body,
        _try_parse_python_tag,
        _try_parse_function_xml,
        _try_parse_portable_body,
        _try_parse_bare_json,
        # last: never shadows a real format, only rescues output that would
        # otherwise be handed to the user as raw text
        _try_parse_flat_call,
    ):
        leftover = extractor(leftover, calls)
        if calls:
            return ParseResult(calls=calls, raw=raw, unparsed=leftover.strip())

    return ParseResult(calls=calls, raw=raw, unparsed=leftover.strip())


def parse_single_block(raw: str) -> ToolCall | None:
    """Convenience: return the first valid call, or None."""
    return next(iter(parse(raw).calls), None)
