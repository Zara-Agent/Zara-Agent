"""
parse_tg_tool_schema.py — extract JSON Schema from _TG_REGISTRY entries.

The legacy tool registry stores its parameter spec in a free-text
"params: ..." line at the end of the description.  This module parses
that line into a JSON Schema dict compatible with the gateway's
Skill signature.

Format examples (all seen in real entries):
  params: path (str)
  params: target (username|id), text
  params: url (str), max_results? (int=10)
  params: target (username|id), text, reply_to? (msg_id), silent? (bool),
          schedule_ts? (unix epoch int), parse_mode? ('md'|'html'|None)

Parsing rules:
  - Split on top-level commas (no nested parens in our format)
  - Strip whitespace
  - For each param: name, optional marker, type expression
  - Type expression: "str" | "int" | "bool" | "float" | "list" | "any"
                     | union of those joined by "|"
                     | quoted literals joined by "|"
                     | "None" -> null
"""

from __future__ import annotations

import re
from typing import Any

# ── type map ────────────────────────────────────────────────────────────────
_PRIMITIVE = {
    "str": {"type": "string"},
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "list": {"type": "array"},
    "dict": {"type": "object"},
    "any": {},  # no type constraint
}

_PARAMS_HEADER = re.compile(r"^\s*params?\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_PARAM = re.compile(
    r"""^\s*
        (?P<name>[A-Za-z_][A-Za-z0-9_]*)
        \s*
        (?P<optional>\?)?
        \s*
        (?:\(
            (?P<type>[^)]+)
        \))?
        \s*$
    """,
    re.VERBOSE,
)


def _parse_type_expr(expr: str) -> dict[str, Any]:
    """Parse a type expression like 'str', 'int|None', or quoted literals."""
    expr = expr.strip()
    if not expr:
        return {}
    parts = [p.strip() for p in expr.split("|") if p.strip()]
    if not parts:
        return {}
    # Detect quoted-literal union: 'md'|'html'|None
    if all(re.fullmatch(r"'[^']*'", p) or p == "None" or p == "null" for p in parts):
        enum = [p[1:-1] for p in parts if p.startswith("'")]
        if "None" in parts or "null" in parts:
            return {"type": "string", "enum": enum + [None]}
        return {"type": "string", "enum": enum}
    # Detect type union (e.g. "str|int", "list|None")
    schemas = []
    nullable = False
    for p in parts:
        if p in ("None", "null"):
            nullable = True
            continue
        s = _PRIMITIVE.get(p.lower())
        if s is not None:
            schemas.append(s)
        else:
            schemas.append({"type": "string"})  # unknown token — treat as string
    if not schemas:
        return {}
    if len(schemas) == 1 and not nullable:
        return schemas[0]
    # multiple types or nullable -> anyOf
    out: dict[str, Any] = {"anyOf": schemas}
    if nullable:
        out["type"] = [s.get("type", "string") for s in schemas if s.get("type")] + ["null"]
        out = {"anyOf": schemas + [{"type": "null"}]}
    return out


def parse_params_block(text: str) -> list[dict[str, Any]] | None:
    """Find the `params: ...` block in `text` and parse it into a list of
    parameter dicts.  Returns None if no params block is found.

    Each returned dict: {name, optional, type_schema, default?}
    """
    m = _PARAMS_HEADER.search(text)
    if not m:
        return None
    body = m.group(1).strip()
    # split on top-level commas
    raw_params: list[str] = []
    depth = 0
    cur = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            raw_params.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        raw_params.append("".join(cur).strip())
    out: list[dict[str, Any]] = []
    for raw in raw_params:
        if not raw:
            continue
        pm = _PARAM.match(raw)
        if not pm:
            continue
        name = pm.group("name")
        optional = pm.group("optional") == "?"
        type_expr = pm.group("type") or ""
        out.append({
            "name": name,
            "optional": optional,
            "type_schema": _parse_type_expr(type_expr) if type_expr else {},
        })
    return out


def to_json_schema(params: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Convert parsed param list to JSON Schema dict (properties + required)."""
    if not params:
        return {"type": "object", "properties": {}, "required": []}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for p in params:
        schema = dict(p["type_schema"]) if p["type_schema"] else {"type": "string"}
        properties[p["name"]] = schema
        if not p["optional"]:
            required.append(p["name"])
    return {"type": "object", "properties": properties, "required": required}


def extract_schema_from_description(description: str) -> dict[str, Any]:
    """Top-level: parse a tool description into a JSON Schema dict."""
    params = parse_params_block(description)
    return to_json_schema(params)
