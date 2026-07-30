"""
validator — type-check parsed tool-call arguments against a tool's JSON schema.

This is a small, hand-rolled validator.  We don't pull in `jsonschema`
because:

  - it's a 200KB dep with a slow import
  - we only need a subset (type checks + required-field checks)
  - we want to coerce string->number/int/bool in a predictable way
    (the model often wraps numbers in quotes)

Two outputs:
  validate_call(...)         -> ValidationResult (ok, coerced_args, errors)
  error_reprompt_message(...) -> a short string the gateway pastes back
                                into the conversation so the model can
                                self-correct on the next turn
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Sentinel for failed coercion
# ---------------------------------------------------------------------------

class _CoerceFailed:
    def __repr__(self) -> str:
        return "<coerce_failed>"

_COERCE_FAILED = _CoerceFailed()


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ValidationError:
    path: str         # e.g. "arguments.count" or "arguments.user.name"
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


@dataclass
class ValidationResult:
    ok: bool
    coerced_args: dict[str, Any]
    errors: list[ValidationError] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


# ---------------------------------------------------------------------------
# Coercion
# ---------------------------------------------------------------------------

def _try_coerce(value: Any, expected: str) -> Any:
    """If `value` is a string and the expected type is number/integer/boolean,
    try to coerce.  Returns _COERCE_FAILED on failure."""
    if not isinstance(value, str):
        return _COERCE_FAILED
    s = value.strip()
    if expected == "number":
        try:
            if "." in s or "e" in s.lower():
                return float(s)
            return int(s)
        except ValueError:
            return _COERCE_FAILED
    if expected == "integer":
        try:
            return int(s)
        except ValueError:
            return _COERCE_FAILED
    if expected == "boolean":
        low = s.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        return _COERCE_FAILED
    return _COERCE_FAILED


# ---------------------------------------------------------------------------
# Type matching
# ---------------------------------------------------------------------------

def _matches_type(value: Any, expected: str, *, coerce: bool) -> tuple[bool, Any]:
    """Return (matches, coerced_value).  coerced_value equals value on match.

    Handles JSON Schema's loose type system:
      - "integer" accepts int (not bool, which is a subclass of int)
      - "number" accepts int or float
      - "string" accepts str
      - "boolean" accepts bool
      - "array" accepts list
      - "object" accepts dict
      - "null" accepts None
    """
    # None handling
    if value is None:
        return (expected == "null", value)

    if expected == "string":
        if isinstance(value, str):
            return (True, value)
        return (False, value)
    if expected == "integer":
        if isinstance(value, bool):
            return (False, value)  # bools are not integers in JSON Schema
        if isinstance(value, int):
            return (True, value)
        if coerce:
            coerced = _try_coerce(value, "integer")
            if coerced is not _COERCE_FAILED:
                return (True, coerced)
        return (False, value)
    if expected == "number":
        if isinstance(value, bool):
            return (False, value)
        if isinstance(value, (int, float)):
            return (True, value)
        if coerce:
            coerced = _try_coerce(value, "number")
            if coerced is not _COERCE_FAILED:
                return (True, coerced)
        return (False, value)
    if expected == "boolean":
        if isinstance(value, bool):
            return (True, value)
        if coerce:
            coerced = _try_coerce(value, "boolean")
            if coerced is not _COERCE_FAILED:
                return (True, coerced)
        return (False, value)
    if expected == "array":
        return (isinstance(value, list), value)
    if expected == "object":
        return (isinstance(value, dict), value)
    if expected == "null":
        return (value is None, value)
    # Unknown type — accept anything
    return (True, value)


# ---------------------------------------------------------------------------
# Recursive validator
# ---------------------------------------------------------------------------

def _validate_value(
    value: Any,
    schema: dict[str, Any],
    path: str,
    errors: list[ValidationError],
    *,
    coerce: bool,
) -> Any:
    """Validate `value` against `schema` (a JSON Schema fragment), appending
    to `errors`.  Returns the (possibly coerced) value."""
    expected_type = schema.get("type")
    if expected_type is not None:
        # Handle "type": ["string", "null"] style unions
        if isinstance(expected_type, list):
            for t in expected_type:
                ok, coerced = _matches_type(value, t, coerce=coerce)
                if ok:
                    value = coerced
                    expected_type = t
                    break
            else:
                errors.append(ValidationError(
                    path=path,
                    message=f"expected one of {expected_type}, got {type(value).__name__}",
                ))
                return value
        else:
            ok, coerced = _matches_type(value, expected_type, coerce=coerce)
            if not ok:
                errors.append(ValidationError(
                    path=path,
                    message=f"expected {expected_type}, got {type(value).__name__}",
                ))
                return value
            value = coerced

    # Enum constraint
    if "enum" in schema:
        if value not in schema["enum"]:
            errors.append(ValidationError(
                path=path,
                message=f"value not in enum {schema['enum']!r}",
            ))

    # For objects, recurse into properties and check required
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for req in required:
            if req not in value:
                errors.append(ValidationError(
                    path=f"{path}.{req}" if path else req,
                    message="required field missing",
                ))
        for k, v in value.items():
            sub_schema = properties.get(k)
            if sub_schema is not None:
                value[k] = _validate_value(
                    v, sub_schema, f"{path}.{k}" if path else k, errors, coerce=coerce,
                )

    # For arrays, recurse into items
    if isinstance(value, list):
        items_schema = schema.get("items")
        if items_schema is not None:
            new_list = []
            for i, item in enumerate(value):
                new_list.append(_validate_value(
                    item, items_schema, f"{path}[{i}]", errors, coerce=coerce,
                ))
            value = new_list

    return value


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate_call(
    spec: dict[str, Any],
    args: dict[str, Any],
    *,
    strict: bool = False,
    coerce: bool = True,
) -> ValidationResult:
    """Validate `args` against the `parameters` schema in `spec`.

    `spec` can be:
      - a tool spec: {"name": ..., "parameters": {"type": "object", ...}}
      - a parameters schema directly: {"type": "object", "properties": ...}
        (in this case we treat the whole dict as the parameters)

    `strict=True` rejects extra fields not declared in `properties`.
    `coerce=True` attempts string->number/int/bool conversion (default).
    """
    if not isinstance(args, dict):
        return ValidationResult(
            ok=False,
            coerced_args={},
            errors=[ValidationError(path="arguments", message="must be an object")],
        )

    # If `spec` looks like a tool spec (has "name" or no "type"), unwrap
    # the "parameters" sub-dict.  Otherwise treat it as the schema itself.
    if "name" in spec or "parameters" in spec:
        params = spec.get("parameters", {}) or {}
    else:
        params = spec
    properties = params.get("properties", {}) or {}
    required = params.get("required", []) or []

    errors: list[ValidationError] = []

    # Required-field check
    for req in required:
        if req not in args:
            errors.append(ValidationError(
                path=f"arguments.{req}",
                message="required field missing",
            ))

    # Strict mode: reject extras
    if strict:
        for k in args:
            if k not in properties:
                errors.append(ValidationError(
                    path=f"arguments.{k}",
                    message="unknown field (strict mode)",
                ))

    # Recursive type-check on each present field
    coerced: dict[str, Any] = {}
    for k, v in args.items():
        sub_schema = properties.get(k)
        if sub_schema is None:
            # No schema for this key — pass through unchanged
            coerced[k] = v
            continue
        coerced[k] = _validate_value(
            v, sub_schema, f"arguments.{k}", errors, coerce=coerce,
        )

    return ValidationResult(
        ok=not errors,
        coerced_args=coerced,
        errors=errors,
    )


def error_reprompt_message(result: ValidationResult) -> str:
    """Build a short user-facing string the gateway pastes into the
    conversation as a synthetic 'user' turn so the model can self-correct."""
    if result.ok:
        return ""
    bullets = "\n".join(f"  - {e}" for e in result.errors)
    return (
        "Your last tool call had argument errors. Please correct and retry:\n"
        f"{bullets}\n"
        "Re-emit the <tool_call> block with the fixed arguments."
    )
