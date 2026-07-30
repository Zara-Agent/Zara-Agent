"""
serialize — wrap tool results in <tool_response> for the next model turn.

The model emitted `<tool_call>{...}</tool_call>` with some `tool_call_id`
(actually we generate the id locally; the model just sees the JSON).
After the gateway runs the tool, it sends back:

    <tool_response tool_call_id="abc123">
    { "ok": true, "data": ... }
    </tool_response>

The model reads that block and continues.  This is the Hermes convention.
"""

from __future__ import annotations

import json
from typing import Any


# Cap on tool response size in the prompt.  A 200KB tool result bloats
# every subsequent turn.  If the real output is bigger, we keep the head
# and tail and replace the middle with a truncation marker.
_MAX_CHARS = 60_000
_KEEP_HEAD = 30_000
_KEEP_TAIL = 20_000


def _truncate(content: str) -> str:
    if len(content) <= _MAX_CHARS:
        return content
    omitted = len(content) - _KEEP_HEAD - _KEEP_TAIL
    return (
        content[:_KEEP_HEAD]
        + f"\n\n... [truncated {omitted:,} chars] ...\n\n"
        + content[-_KEEP_TAIL:]
    )


def _to_jsonable(obj: Any) -> Any:
    """Make `obj` JSON-serializable.  Falls back to repr() on unknowns."""
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "to_dict"):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return _to_jsonable(obj.__dict__)
        except Exception:
            pass
    return repr(obj)


def serialize_tool_result(
    name: str,
    content: Any,
    tool_call_id: str = "",
    ok: bool = True,
) -> str:
    """Build a <tool_response> block.

    `content` can be:
      - a string  -> used as-is (after truncation)
      - anything else -> JSON-serialized with _to_jsonable fallback
    """
    if isinstance(content, str):
        body = _truncate(content)
    else:
        try:
            body = _truncate(json.dumps(_to_jsonable(content), ensure_ascii=False, indent=2))
        except Exception as e:
            body = _truncate(f"<unserializable: {type(content).__name__}: {e}>")

    if not ok:
        # Prefix with a loud, explicit error marker the model cannot
        # pattern-match as success.  The system prompt tells the model
        # that ok="false" means the operation did NOT happen, but a
        # weak prefix (just a leading "[error]") gets ignored by some
        # smaller models in the same way as a passing comment.  Use
        # both the prefix AND the attribute so any model that reads
        # either one should still tell the user the call failed.
        if not body.lstrip().startswith("[error]"):
            body = f"[error] THE TOOL CALL FAILED — do not tell the user it succeeded. {body}"

    attrs = []
    if tool_call_id:
        attrs.append(f'tool_call_id="{tool_call_id}"')
    if name:
        attrs.append(f'name="{name}"')
    if not ok:
        attrs.append('ok="false"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""
    return f"<tool_response{attr_str}>\n{body}\n</tool_response>"


def safe_content_for_log(content: Any, max_chars: int = 2000) -> str:
    """Truncate a tool result for log lines (no XML wrapping, just text)."""
    if isinstance(content, str):
        s = content
    else:
        try:
            s = json.dumps(_to_jsonable(content), ensure_ascii=False)
        except Exception:
            s = repr(content)
    if len(s) > max_chars:
        s = s[:max_chars] + f"... [truncated, total {len(s):,} chars]"
    return s
