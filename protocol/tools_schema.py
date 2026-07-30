"""
tools_schema — turn tool definitions into the <tools> block the model sees.

Two paths into the same output:

  1. tools_to_block([...specs...])        — explicit, what the gateway uses
  2. spec_from_signature(name, desc, sig)  — convenience for built-in tools
                                              whose schema is just a function
                                              signature

The output is plain text (the literal `<tools>...</tools>` string).  The
gateway embeds it in the system prompt and ships it to the model.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Spec format
# ---------------------------------------------------------------------------
# A "spec" is a dict with at least:
#   {
#     "name": str,
#     "description": str,
#     "parameters": {   # JSON Schema
#         "type": "object",
#         "properties": {...},
#         "required": [...]
#     }
#   }


def tool_to_block(spec: dict[str, Any]) -> str:
    """Render one tool spec as a JSON object on a single line."""
    # We want one tool per line, not pretty-printed, so the model can
    # see them as a clean list.
    import json
    return json.dumps(spec, ensure_ascii=False, separators=(",", ":"))


def tools_to_block(specs: list[dict[str, Any]]) -> str:
    """Render a list of tool specs as JSON-lines inside <tools>...</tools>."""
    if not specs:
        return "<tools>\n</tools>"
    inner = "\n".join(tool_to_block(s) for s in specs)
    return f"<tools>\n{inner}\n</tools>"


def wrap_in_tools_tag(body: str) -> str:
    """Wrap a pre-rendered block in <tools> tags if it isn't already."""
    body = body.strip()
    if body.startswith("<tools>") and body.endswith("</tools>"):
        return body
    return f"<tools>\n{body}\n</tools>"


def build_full_tools_section(specs: list[dict[str, Any]]) -> str:
    """The full block the gateway appends to the system prompt.

    Currently identical to tools_to_block; the indirection leaves room for
    adding per-model hints (e.g. "use snake_case" or "wrap in <tool_call>")
    later without rewriting call sites.
    """
    return tools_to_block(specs)


# ---------------------------------------------------------------------------
# spec_from_signature
# ---------------------------------------------------------------------------

_PY_BUILTINS_AS_TYPES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
    "Any": "string",  # fall back to string when we can't be specific
}


def _annotation_to_schema(ann: ast.AST) -> dict[str, Any]:
    """Convert a Python annotation AST node to a JSON Schema fragment."""
    if isinstance(ann, ast.Name):
        name = ann.id
        if name in _PY_BUILTINS_AS_TYPES:
            return {"type": _PY_BUILTINS_AS_TYPES[name]}
        # Unknown type — be permissive
        return {"type": "string"}
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return {"type": _PY_BUILTINS_AS_TYPES.get(ann.value, "string")}
    # Optional[X], Union[X, Y], list[X], etc.
    if isinstance(ann, ast.Subscript):
        base = ann.value
        if isinstance(base, ast.Name):
            if base.id in ("Optional", "Union"):
                # typing.Optional[X] / Union[X, None] -> X with nullable=True
                inner = _annotation_to_schema(ann.slice)
                t = inner.get("type")
                if isinstance(t, str):
                    inner = {**inner, "nullable": True}
                elif isinstance(t, list):
                    inner = {**inner, "nullable": True}
                return inner
            if base.id == "list":
                return {"type": "array", "items": _annotation_to_schema(ann.slice)}
            if base.id == "dict":
                return {"type": "object"}
    # Anything else — fall back to string
    return {"type": "string"}


def spec_from_signature(
    name: str,
    description: str,
    signature: str,
) -> dict[str, Any]:
    """Build a tool spec from a Python-style signature string.

    Example:
        spec_from_signature(
            "send_message",
            "Send a Telegram message to a chat id.",
            "(chat_id: int, text: str, silent: bool = False)",
        )

    Returns a spec dict with name, description, and a JSON-Schema
    parameters object.  `silent` with a default value is NOT marked
    required; bare parameters ARE.

    The signature is parsed via ast.parse, not regex — that way we
    handle nested brackets, default values of any literal type, and
    forward references without writing a mini-language.
    """
    sig = signature.strip()
    if not sig.startswith("("):
        sig = f"({sig})"
    if not sig.endswith(")"):
        sig = sig + ")"

    src = f"def _f{sig}: pass"
    try:
        tree = ast.parse(src).body[0]
    except SyntaxError as e:
        raise ValueError(
            f"Could not parse signature {signature!r}: {e}"
        ) from None

    args = tree.args
    # Build a single ordered list of args (positional + kwonly)
    all_args = list(args.args) + list(args.kwonlyargs)

    properties: dict[str, Any] = {}
    required: list[str] = []

    # Defaults line up at the tail of args.args
    defaults = list(args.defaults)
    n_defaults = len(defaults)
    n_args = len(args.args)
    for i, a in enumerate(args.args):
        default_idx = i - (n_args - n_defaults)
        has_default = default_idx >= 0
    # Re-iterate cleanly:
    for idx, a in enumerate(all_args):
        ann = a.annotation
        schema = _annotation_to_schema(ann) if ann is not None else {"type": "string"}
        properties[a.arg] = schema
        # Determine default presence:
        if a in args.kwonlyargs:
            kw_defaults = args.kw_defaults
            has_default = kw_defaults[idx - len(args.args)] is not None
        else:
            # positional/regular: defaults align at the tail
            offset = idx - (n_args - n_defaults)
            has_default = offset >= 0
        if not has_default:
            required.append(a.arg)

    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def spec_from_function(func: Callable, description: str | None = None) -> dict[str, Any]:
    """Build a tool spec directly from a Python function.

    `func.__doc__` is used as the description if `description` isn't given.
    """
    name = func.__name__
    desc = (description or (func.__doc__ or "")).strip()
    desc = textwrap.dedent(desc).strip()
    sig = str(inspect.signature(func))
    return spec_from_signature(name, desc, sig)
