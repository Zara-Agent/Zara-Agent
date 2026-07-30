"""
protocol — wire format between Zara's gateway and the model.

Five modules, each small and testable:

  messages     ChatML-style dataclasses + Hermes system prompt template
  tools_schema convert tool specs to the <tools> block the model sees
  parse        pull <tool_call> blocks out of raw model output
  serialize    wrap tool results in <tool_response> for the next turn
  validator    type-check parsed args against a tool's JSON schema

The point: nothing here knows about Telegram, Ollama, or async loops.
It's just text in, text out.  The gateway owns the I/O.
"""

from .messages import (
    SystemMessage,
    UserMessage,
    AssistantMessage,
    ToolMessage,
    messages_to_dicts,
    HERMES_SYSTEM_TEMPLATE,
    build_hermes_system_prompt,
)
from .tools_schema import (
    tool_to_block,
    tools_to_block,
    wrap_in_tools_tag,
    build_full_tools_section,
    spec_from_signature,
)
from .parse import ToolCall, ParseResult, parse, parse_single_block
from .serialize import serialize_tool_result, safe_content_for_log
from .validator import (
    ValidationError,
    ValidationResult,
    validate_call,
    error_reprompt_message,
)

__all__ = [
    "SystemMessage",
    "UserMessage",
    "AssistantMessage",
    "ToolMessage",
    "messages_to_dicts",
    "HERMES_SYSTEM_TEMPLATE",
    "build_hermes_system_prompt",
    "tool_to_block",
    "tools_to_block",
    "wrap_in_tools_tag",
    "build_full_tools_section",
    "spec_from_signature",
    "ToolCall",
    "ParseResult",
    "parse",
    "parse_single_block",
    "serialize_tool_result",
    "safe_content_for_log",
    "ValidationError",
    "ValidationResult",
    "validate_call",
    "error_reprompt_message",
]
