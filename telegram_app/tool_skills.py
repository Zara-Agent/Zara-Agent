"""Registers the Telegram tool registry as gateway skills."""

import core.android_agent as agent_mod
from gateway import Gateway, Skill
from tools.parse_tg_tool_schema import extract_schema_from_description
from telegram_app.log import logger


# Tools that deliver to a chat via a `target` param but whose name does
# NOT contain "send" — these must also be pinned to the current chat.
_CHAT_TARGET_TOOLS = {
    "create_and_send_file", "upload_file", "reply_to_message",
}

# Read-side tools where a missing/hallucinated `target` should DEFAULT to
# the current chat (not be forced — cross-chat reads are legitimate).
# "download the file I sent" / "check the last messages" must not die on
# entity-resolution because the model guessed a username.
_CHAT_DEFAULT_TOOLS = {
    "download_media", "get_messages", "search_messages", "mark_as_read",
}

# Placeholder targets the model invents instead of a real peer. These used to
# be passed through verbatim to _resolve(), which looks a non-numeric target up
# as a Telegram USERNAME -- so download_media(target="chat") died with
# 'No user has "chat" as username' and Owner's resume PDF was never read
# (2026-08-06 12:51). Filling the target only when it was MISSING wasn't
# enough: a wrong target is just as useless as no target, and on these
# read-side tools the current chat is the only sane meaning.
#
# Deliberately excluded: "me" and "self", which Telethon already resolves to
# Saved Messages -- those are real destinations, not placeholders.
_PLACEHOLDER_TARGETS = {
    "chat", "this chat", "this_chat", "thischat", "the chat",
    "current", "current chat", "current_chat", "currentchat",
    "here", "this", "this conversation", "conversation",
}


def _register_tg_registry_as_skills(gw: Gateway):
    """Promote every entry in agent._TG_REGISTRY to a gateway Skill.

    The legacy registry stores its parameter spec as a free-text
    'params: ...' line in the description.  We parse that into JSON
    Schema with parse_tg_tool_schema.  The callable signature is
    `fn(params: dict, _fn: Callable | None = None) -> Awaitable[result]`.
    We wrap it to the gateway's `(args, ctx) -> result` signature.
    """
    count = 0
    long_tail = 0
    for tool_name, meta in agent_mod._TG_REGISTRY.items():
        try:
            # send_reaction: was dropped because the small model looped
            # (guessing target/message_id, retrying invalid emojis, NOT_MODIFIED).
            # Safe to re-enable now - the wrapper below auto-fills target +
            # message_id from CallContext, and the tool short-circuits on
            # NOT_MODIFIED so retries can't burn tool rounds. 2026-07-24.
            desc = meta.get("description", tool_name) or tool_name
            schema = extract_schema_from_description(desc)
            fn = meta.get("fn")
            if fn is None:
                continue
            def make_skill_fn(_fn, _name):
                async def skill_fn(args, *, ctx):
                    args = dict(args or {})
                    # Safety: any tool that delivers to a chat must target
                    # the CURRENT chat.  Override whatever the LLM
                    # hallucinated so files/messages never leak to another
                    # conversation.  This must catch more than `send_*`:
                    # `create_and_send_file` was the live leak — it starts
                    # with `create_`, slipped the old `send_` check, and
                    # delivered to the LLM-chosen id (e.g. a guest's).
                    if ctx is not None and ctx.chat_id is not None and (
                        _name in _CHAT_TARGET_TOOLS or "send" in _name
                    ):
                        args["target"] = str(ctx.chat_id)
                    # send_reaction: also auto-fill message_id from the
                    # message we're responding to. Docstring promises it; now
                    # it actually happens.
                    if (_name == "send_reaction" and ctx is not None
                            and ctx.message_id is not None
                            and not args.get("message_id")):
                        args["message_id"] = int(ctx.message_id)
                    # Read-side default: current chat when the target is
                    # omitted OR is a placeholder the model made up.
                    if (ctx is not None and ctx.chat_id is not None
                            and _name in _CHAT_DEFAULT_TOOLS):
                        _t = args.get("target")
                        _bogus = (isinstance(_t, str)
                                  and _t.strip().lower() in _PLACEHOLDER_TARGETS)
                        if not _t or _bogus:
                            if _bogus:
                                logger.info(
                                    "%s: replacing placeholder target %r with "
                                    "chat %s", _name, _t, ctx.chat_id)
                            args["target"] = str(ctx.chat_id)
                    return await _fn(args)
                skill_fn.__name__ = f"tg_{_name}"
                return skill_fn
            # Strip the "params: ..." trailer from the description for the model
            import re as _re
            clean_desc = _re.sub(r"\n*\s*params?\s*:.*$", "", desc, flags=_re.DOTALL).strip()
            if not clean_desc:
                clean_desc = tool_name
            # Promote critical messaging/file/web tools to always-on so the
            # LLM can use them in a single turn without search_tools().
            always_on = tool_name in {
                "send_message", "send_file", "send_photo", "send_location",
                "send_poll", "send_album", "send_contact",
                "forward_messages", "download_media", "get_messages",
                "get_dialogs", "search_messages", "mark_as_read",
                "create_and_send_file", "edit_message", "delete_messages",
                "get_me", "get_user_info", "resolve_entity",
                "web_fetch", "web_search", "find_files",
            }
            skill = Skill(
                name=tool_name,
                description=clean_desc,
                parameters=schema,
                fn=make_skill_fn(fn, tool_name),
                required=schema.get("required", []),
                category="telegram",
                always_on=always_on,
                tags=["telegram", "user-account"],
            )
            gw.registry.add(skill)
            count += 1
            if always_on:
                logger.debug(f"promoted {tool_name} to always-on")
            else:
                long_tail += 1
        except Exception as e:
            logger.warning(f"could not wrap tg tool {tool_name!r}: {e}")
    logger.info(f"promoted {count} telegram tools to long-tail skills")
