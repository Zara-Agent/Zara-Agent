"""
telegram_tools.py — Full Telegram User-Account Tool Suite for Zara
==================================================================
Drop this file next to agent.py and add at the top of agent.py:
    from telegram_tools import register_telegram_tools
Then after your client is initialised:
    register_telegram_tools(client, tool_registry)

'tool_registry' is whatever dict / list you store your tools in.
Every tool follows the same signature pattern already used by agent.py.
"""

import asyncio
import io
import json
import logging
import mimetypes
import os
import re
import textwrap
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from telethon import TelegramClient, functions, types as tl
from telethon.tl import functions as tlfn
from telethon.tl.functions.channels import (
    CreateChannelRequest,
    EditAdminRequest,
    EditBannedRequest,
    EditTitleRequest,
    EditPhotoRequest,
    GetFullChannelRequest,
    InviteToChannelRequest,
    JoinChannelRequest,
    LeaveChannelRequest,
)
from telethon.tl.functions.contacts import (
    AddContactRequest,
    BlockRequest,
    DeleteContactsRequest,
    UnblockRequest,
)
from telethon.tl.functions.messages import (
    CreateChatRequest,
    DeleteMessagesRequest,
    EditMessageRequest,
    ForwardMessagesRequest,
    GetDialogsRequest,
    GetHistoryRequest,
    SaveDraftRequest,
    SendMediaRequest,
    SendMessageRequest,
    SendReactionRequest,
    SendScheduledMessagesRequest,
    SetTypingRequest,
    UnpinAllMessagesRequest,
    UpdatePinnedMessageRequest,
)
from telethon.tl.functions.photos import (
    DeletePhotosRequest,
    GetUserPhotosRequest,
    UploadProfilePhotoRequest,
)
from telethon.tl.functions.users import GetFullUserRequest
from telethon.tl.types import (
    ChatAdminRights,
    ChatBannedRights,
    DocumentAttributeAudio,
    DocumentAttributeFilename,
    DocumentAttributeVideo,
    InputMediaUploadedDocument,
    InputMediaUploadedPhoto,
    InputPeerEmpty,
    MessageEntityBold,
    MessageEntityCode,
    MessageEntityPre,
    PeerChannel,
    PeerChat,
    PeerUser,
    ReactionEmoji,
    SendMessageTypingAction,
    TypeInputPeer,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_DOWNLOADS_DIR = Path(os.path.expanduser("~")) / "zara_downloads"
_UPLOADS_DIR   = Path(os.path.expanduser("~")) / "zara_uploads"
_CUSTOM_TOOLS_FILE = Path(os.path.expanduser("~")) / ".zara_custom_tools.json"

_DOWNLOADS_DIR.mkdir(exist_ok=True)
_UPLOADS_DIR.mkdir(exist_ok=True)

logger = logging.getLogger(__name__)


def _ok(data: Any = None, msg: str = "ok") -> Dict:
    return {"status": "ok", "message": msg, **({"data": data} if data is not None else {})}


def _err(msg: str) -> Dict:
    return {"status": "error", "message": msg}


# Project code subdirs (for "send system_prompt.py" → core/system_prompt.py).
_PROJECT_SUBDIRS = (
    ".", "core", "gateway", "tools", "memory_layer", "agents",
    "utils", "scripts", "tests", "legacy", "protocol", "cron",
    "handlers", "friday", "data",
)


def resolve_local_file(raw: str) -> Optional[Path]:
    """Find a local file the user asked to send, even when the model gives
    just a basename or a wrong dir.  Searches, in order:
      1. the path as given (expanded)
      2. project code subdirs (basename)
      3. the file dirs where downloads/uploads/media actually land
         (~/zara_downloads, ~/zara_uploads — recursively)
      4. the phone's Download folders (one level deep)
    Returns the newest match, or None.
    """
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.exists() and p.is_file():
        return p
    base = os.path.basename(raw.rstrip("/"))
    if not base:
        return None
    home = Path.home()
    cwd = Path.cwd()
    # 2. project subdirs (exact basename)
    for sub in _PROJECT_SUBDIRS:
        c = cwd / sub / base
        if c.is_file():
            return c
    # 3 + 4. real file locations (memory/bootstrap, downloads, uploads, sdcard)
    candidates: list[Path] = []
    for root, recursive in (
        (cwd / ".memory", True),          # project bootstrap + per-day memory
        (home / ".memory", True),         # home bootstrap memory
        (home / ".agent_data", True),     # agent data (cron, reminders, etc.)
        (home / "zara_downloads", True),
        (home / "zara_uploads", True),
        (home / "storage" / "downloads", False),
        (Path("/sdcard/Download"), False),
        (Path("/sdcard"), False),
        (home, False),
    ):
        try:
            if not root.exists():
                continue
            if recursive:
                candidates += [h for h in root.rglob(base) if h.is_file()]
            else:
                candidates += [h for h in root.glob(base) if h.is_file()]
                candidates += [h for h in root.glob("*/" + base) if h.is_file()]
        except Exception:
            continue
    if candidates:
        return max(candidates, key=lambda h: h.stat().st_mtime)
    return None


async def _resolve(client: TelegramClient, target: str):
    """Resolve username / phone / int peer_id to a Telethon entity.

    Falls back to returning the raw target string/int when resolution
    fails so Telethon's own entity lookup (used by send_message,
    send_file, etc.) can handle it.  This avoids "Could not find the
    input entity" errors on numeric IDs that the client hasn't cached."""
    try:
        if target.lstrip("-").isdigit():
            return await client.get_entity(int(target))
        return await client.get_entity(target)
    except Exception:
        # Return raw int or string — send_message/send_file resolve
        # themselves and often succeed where get_entity fails.
        if target.lstrip("-").isdigit():
            return int(target)
        return target


def _fmt_msg(m) -> Dict:
    """Flatten a Telethon Message to a plain dict."""
    return {
        "id": m.id,
        "date": str(m.date),
        "text": m.message or "",
        "from_id": str(m.from_id) if m.from_id else None,
        "media_type": type(m.media).__name__ if m.media else None,
        "reply_to": m.reply_to.reply_to_msg_id if m.reply_to else None,
        "views": getattr(m, "views", None),
        "pinned": getattr(m, "pinned", False),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. MESSAGING
# ─────────────────────────────────────────────────────────────────────────────

async def tool_send_message(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a text message to any user / group / channel.
    params: target (username|id), text, reply_to? (msg_id), silent? (bool),
            schedule_ts? (unix epoch int), parse_mode? ('md'|'html'|None)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        schedule = None
        if params.get("schedule_ts"):
            schedule = datetime.fromtimestamp(int(params["schedule_ts"]), tz=timezone.utc)
        msg = await client.send_message(
            entity,
            params["text"],
            reply_to=params.get("reply_to"),
            silent=params.get("silent", False),
            schedule=schedule,
            parse_mode=params.get("parse_mode", "md"),
            link_preview=params.get("link_preview", True),
        )
        return _ok({"message_id": msg.id}, "Message sent")
    except Exception as e:
        return _err(str(e))


async def tool_edit_message(client: TelegramClient, params: Dict) -> Dict:
    """
    Edit a sent message.
    params: target, message_id (int), new_text, parse_mode?
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        msg = await client.edit_message(
            entity,
            int(params["message_id"]),
            params["new_text"],
            parse_mode=params.get("parse_mode", "md"),
            link_preview=params.get("link_preview", True),
        )
        return _ok({"message_id": msg.id}, "Message edited")
    except Exception as e:
        return _err(str(e))


async def tool_delete_messages(client: TelegramClient, params: Dict) -> Dict:
    """
    Delete one or more messages.
    params: target, message_ids (list[int]), revoke? (bool, default True)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        ids = [int(i) for i in params["message_ids"]]
        await client.delete_messages(entity, ids, revoke=params.get("revoke", True))
        return _ok(msg=f"Deleted {len(ids)} message(s)")
    except Exception as e:
        return _err(str(e))


async def tool_forward_messages(client: TelegramClient, params: Dict) -> Dict:
    """
    Forward messages from one chat to another.
    params: from_target, to_target, message_ids (list[int]), drop_author? (bool)
    """
    try:
        src  = await _resolve(client, str(params["from_target"]))
        dest = await _resolve(client, str(params["to_target"]))
        ids  = [int(i) for i in params["message_ids"]]
        fwd  = await client.forward_messages(dest, ids, src, drop_author=params.get("drop_author", False))
        return _ok({"forwarded_count": len(fwd)})
    except Exception as e:
        return _err(str(e))


async def tool_pin_message(client: TelegramClient, params: Dict) -> Dict:
    """
    Pin a message in a chat.
    params: target, message_id (int), notify? (bool, default False)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client.pin_message(entity, int(params["message_id"]), notify=params.get("notify", False))
        return _ok(msg="Message pinned")
    except Exception as e:
        return _err(str(e))


async def tool_unpin_all_messages(client: TelegramClient, params: Dict) -> Dict:
    """Unpin all messages in a chat. params: target"""
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(UnpinAllMessagesRequest(peer=entity))
        return _ok(msg="All messages unpinned")
    except Exception as e:
        return _err(str(e))


async def tool_get_messages(client: TelegramClient, params: Dict) -> Dict:
    """
    Fetch message history from a chat.
    params: target, limit? (int, default 20), offset_id? (int), search? (str)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        msgs = await client.get_messages(
            entity,
            limit=int(params.get("limit", 20)),
            offset_id=int(params.get("offset_id", 0)),
            search=params.get("search"),
        )
        return _ok([_fmt_msg(m) for m in msgs])
    except Exception as e:
        return _err(str(e))


async def tool_search_messages(client: TelegramClient, params: Dict) -> Dict:
    """
    Global search across all chats or inside a specific chat.
    params: query, target? (chat to search in, omit for global), limit? (int)
    """
    try:
        entity = None
        if params.get("target"):
            entity = await _resolve(client, str(params["target"]))
        msgs = await client.get_messages(
            entity,
            search=params["query"],
            limit=int(params.get("limit", 30)),
        )
        return _ok([_fmt_msg(m) for m in msgs])
    except Exception as e:
        return _err(str(e))


async def tool_set_typing(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a typing action to a chat.
    params: target, action? ('typing'|'upload_photo'|'upload_document'|'record_audio'|'cancel')
    """
    action_map = {
        "typing":          SendMessageTypingAction(),
        "upload_photo":    tl.SendMessageUploadPhotoAction(progress=0),
        "upload_document": tl.SendMessageUploadDocumentAction(progress=0),
        "record_audio":    tl.SendMessageRecordAudioAction(),
        "cancel":          tl.SendMessageCancelAction(),
    }
    try:
        entity = await _resolve(client, str(params["target"]))
        action = action_map.get(params.get("action", "typing"), SendMessageTypingAction())
        await client(SetTypingRequest(peer=entity, action=action))
        return _ok(msg="Typing action sent")
    except Exception as e:
        return _err(str(e))


# All valid Telegram default reactions — used as fallbacks so a salvage
# never itself hits REACTION_INVALID.
_FALLBACK_REACTIONS = ["👍", "❤", "🔥", "🎉", "🤣", "😁"]


def _reaction_candidates(raw: str) -> list:
    """Build an ordered list of emoji to try: the model's choice first
    (cleaned), then universally-allowed fallbacks. The model sometimes
    sends a stray space, a variation selector Telegram dislikes, or a
    non-emoji token (':+1:', 'thumbs up') — none of which are valid
    reactions. We salvage what we can and degrade to a safe default."""
    out: list = []
    raw = (raw or "").strip()
    # Only trust it as a reaction if it actually contains a non-ASCII
    # (emoji-ish) char — 'thumbsup'/'+1' are ASCII junk; skip straight
    # to fallbacks.
    if raw and any(ord(c) > 127 for c in raw):
        out.append(raw)
        no_vs = raw.replace("️", "")          # drop variation selector
        if no_vs and no_vs != raw:
            out.append(no_vs)
    for f in _FALLBACK_REACTIONS:
        if f not in out:
            out.append(f)
    return out


async def tool_send_reaction(client: TelegramClient, params: Dict) -> Dict:
    """
    React to the user's current message with a FITTING emoji. You do NOT
    need a message_id or target — they are filled in automatically. Just
    choose a VALID Telegram reaction emoji that fits: 🤣 funny, ❤️
    sweet, 🔥 cool, 👍 ack, 🙏 thanks, 😱 surprising, 🤨 skeptical, 😢
    sad, 🎉 celebrate, 🥰 affectionate, 👏 well-done. Pick what fits —
    don't default to 👍. (Note: emojis outside Telegram's reaction set,
    e.g. 😂 or 🙄, get rejected — use 🤣 / 🤨 instead.)
    params: emoji (str, the single reaction emoji that fits)
    """
    try:
        target = params.get("target")
        msg_id_raw = params.get("message_id")
        if not target:
            return _err("no chat to react in (target not available)")
        entity = await _resolve(client, str(target))

        # main_v2 auto-fills message_id from CallContext, but only on the
        # handlers that pass it through. The sticker and video paths call
        # handle_user_message WITHOUT message_id, so ctx.message_id is None
        # there and this failed with "no message to react to" -- which is
        # what Owner hit on a sticker (2026-08-17).
        #
        # Rather than chase every call site, recover the target here: the
        # docstring promises "the user's current message", so find the most
        # recent INCOMING message in this chat. Fixes all paths at once and
        # stays correct if a new handler forgets the same argument.
        msg_id = None
        if msg_id_raw not in (None, ""):
            try:
                msg_id = int(msg_id_raw)
            except (TypeError, ValueError):
                msg_id = None       # a model-supplied string like "current"
        if msg_id is None:
            async for m in client.iter_messages(entity, limit=12):
                if not getattr(m, "out", False):   # skip Zara's own messages
                    msg_id = m.id
                    break
            if msg_id is None:
                return _err("no incoming message to react to in this chat")
            logger.info("send_reaction: message_id missing, using latest "
                        "incoming id=%s", msg_id)
    except Exception as e:
        return _err(str(e))

    last_err = None
    requested = str(params.get("emoji", ""))
    logger.info("send_reaction: model requested %r", requested)  # DIAG
    for emo in _reaction_candidates(requested):
        try:
            await client(SendReactionRequest(
                peer=entity, msg_id=msg_id,
                reaction=[ReactionEmoji(emoticon=emo)],
            ))
            logger.info("send_reaction: %r succeeded", emo)  # DIAG
            return _ok(msg=f"Reacted with {emo}")
        except Exception as e:
            last_err = e
            es = str(e)
            esl = es.lower()
            logger.info("send_reaction: %r failed: %s", emo, es[:80])  # DIAG
            # The reaction is already on the message — that's the desired
            # end state, treat as success (and stop the model retrying).
            if "not modified" in esl or "MESSAGE_NOT_MODIFIED" in es:
                return _ok(msg=f"Already reacted with {emo}")
            # Only try the next candidate when the emoji itself was the
            # problem; a real error (perms, msg gone) should surface now.
            if "REACTION_INVALID" in es or "only emoji" in esl:
                continue
            return _err(es)
    return _err(f"all reactions rejected (last: {last_err})")


async def tool_set_draft(client: TelegramClient, params: Dict) -> Dict:
    """
    Set or clear a draft in a chat.
    params: target, text (str, empty string to clear), reply_to? (int)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(SaveDraftRequest(
            peer=entity,
            message=params.get("text", ""),
            reply_to_msg_id=params.get("reply_to"),
        ))
        return _ok(msg="Draft saved")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 2. MEDIA & FILES
# ─────────────────────────────────────────────────────────────────────────────

async def tool_send_file(client: TelegramClient, params: Dict) -> Dict:
    """
    Send any local file (photo, video, audio, document, voice note, etc.).
    params: target, file_path, caption?, as_document? (bool, default False),
            voice? (bool), video_note? (bool), reply_to? (int)

    Resolves the path broadly (project subdirs + download/upload/media
    dirs) so "send me that video" works even when the model gives just a
    basename or a slightly-wrong path. See resolve_local_file().
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        raw = str(params["file_path"])
        fp = resolve_local_file(raw)
        if fp is None:
            return _err(
                f"File not found: {raw}. I looked in the project, "
                f"~/zara_downloads, ~/zara_uploads and Downloads. If you know "
                f"the folder, tell me the full path.")
        msg = await client.send_file(
            entity,
            str(fp),
            caption=params.get("caption", ""),
            force_document=params.get("as_document", False),
            voice_note=params.get("voice", False),
            video_note=params.get("video_note", False),
            reply_to=params.get("reply_to"),
        )
        return _ok({"message_id": msg.id}, f"Sent {fp.name}")
    except Exception as e:
        return _err(str(e))


async def tool_send_photo(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a photo with optional caption.
    params: target, file_path, caption?, spoiler? (bool), reply_to?
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        raw = str(params["file_path"])
        fp = resolve_local_file(raw)
        if fp is None:
            return _err(
                f"Photo not found: {raw}. I looked in the project, "
                f"~/zara_downloads, ~/zara_uploads and Downloads.")
        msg = await client.send_file(
            entity,
            str(fp),
            caption=params.get("caption", ""),
            reply_to=params.get("reply_to"),
            spoiler=params.get("spoiler", False),
        )
        return _ok({"message_id": msg.id}, "Photo sent")
    except Exception as e:
        return _err(str(e))


async def tool_send_album(client: TelegramClient, params: Dict) -> Dict:
    """
    Send multiple files as a media album (up to 10).
    params: target, file_paths (list[str]), caption?
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        paths = [str(Path(p).expanduser()) for p in params["file_paths"]]
        msgs = await client.send_file(
            entity,
            paths,
            caption=params.get("caption", ""),
        )
        return _ok({"count": len(msgs)}, "Album sent")
    except Exception as e:
        return _err(str(e))


def _msg_filename(m) -> str:
    """Best-effort filename of a message's media ('' if none)."""
    try:
        doc = getattr(getattr(m, "media", None), "document", None)
        for attr in getattr(doc, "attributes", []) or []:
            fn = getattr(attr, "file_name", None)
            if fn:
                return fn
    except Exception:
        pass
    return ""


def _media_kind(m) -> str:
    """Coarse media-type keyword for matching ('' if none)."""
    for attr in ("photo", "video", "voice", "audio", "gif", "sticker"):
        if getattr(m, attr, None):
            return attr
    if getattr(m, "document", None):
        return "document file"
    return ""


def _media_haystack(m) -> str:
    """All searchable text for a media message: filename + caption + kind."""
    caption = getattr(m, "message", None) or getattr(m, "text", None) or ""
    return " ".join(p for p in (_msg_filename(m), caption, _media_kind(m)) if p)


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tokens(s: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+", s.lower()) if len(t) >= 3}


def _find_media(messages, hint: str):
    """Pick the best media message for `hint`. Returns (msg, note).
    note is None on a confident match, else a human string explaining the
    fuzzy/fallback pick (surfaced to the caller so it can double-check).
    messages must be newest-first and already filtered to media only."""
    if not messages:
        return None, None
    if not hint:
        return messages[0], None
    h_alnum = _alnum(hint)
    h_tokens = _tokens(hint)
    # 1) normalized-alnum substring (handles case/space/punct differences,
    #    e.g. "my resume" vs "Owner_Resume_2026.pdf").
    for m in messages:
        if h_alnum and h_alnum in _alnum(_media_haystack(m)):
            return m, None
    # 2) token overlap — any hint word (>=3 chars) present in the haystack.
    for m in messages:
        if h_tokens & _tokens(_media_haystack(m)):
            return m, None
    # 3) last resort: newest media, flagged so the caller knows it's a guess.
    return messages[0], (f"no media matched {hint!r}; returned the newest "
                         "media in the chat instead — verify it's the right one")


async def tool_download_media(client: TelegramClient, params: Dict) -> Dict:
    """
    Download media (file/photo/video/voice/document) from a message to disk
    so you can read/analyze/use it. message_id is OPTIONAL: omit it and the
    LATEST message with media in the chat is used — so "download the file I
    just sent" works without knowing any id. Pass filename_hint (e.g.
    'resume' or '.pdf') to pick the newest media whose filename matches.
    params: target, message_id? (int), filename_hint? (str),
            save_dir? (str, default ~/zara_downloads)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        msg = None
        notes = []
        if params.get("message_id"):
            msg = await client.get_messages(entity, ids=int(params["message_id"]))
            if not msg or not msg.media:
                # Don't dead-end — the id was wrong/media-less; fall through to
                # the search path instead of forcing the model to retry.
                notes.append(f"message {params['message_id']} had no media; "
                             "searched the chat instead")
                msg = None
        if msg is None:
            # Normal path: the model rarely knows message ids ("download the pdf
            # I sent" comes with none). Scan recent media and fuzzy-match the
            # hint over filename + caption + media-kind.
            hint = str(params.get("filename_hint", "")).strip()
            media_msgs = [m async for m in client.iter_messages(entity, limit=200)
                          if getattr(m, "media", None)]
            msg, fnote = _find_media(media_msgs, hint)
            if msg is None:
                what = f" matching {hint!r}" if hint else ""
                return _err(f"No media message{what} found in the last 200 messages")
            if fnote:
                notes.append(fnote)
        save_dir = Path(params.get("save_dir", str(_DOWNLOADS_DIR))).expanduser()
        save_dir.mkdir(parents=True, exist_ok=True)
        path = await client.download_media(msg, file=str(save_dir))
        if not path:
            return _err("Telethon returned no path — media may be unsupported")
        result = {"saved_to": str(path), "filename": Path(path).name,
                  "message_id": msg.id}
        if notes:
            result["note"] = "; ".join(notes)
        return _ok(result, f"Downloaded to {path}"
                   + (f" ({result['note']})" if notes else ""))
    except Exception as e:
        return _err(str(e))


async def tool_create_and_send_file(client: TelegramClient, params: Dict) -> Dict:
    """
    Create a text/code file on-device and send it to a chat.
    params: target, filename, content (str), caption?, as_document? (bool)
    """
    try:
        fp = _UPLOADS_DIR / params["filename"]
        fp.write_text(params["content"], encoding="utf-8")
        entity = await _resolve(client, str(params["target"]))
        msg = await client.send_file(
            entity,
            str(fp),
            caption=params.get("caption", f"📄 {params['filename']}"),
            force_document=params.get("as_document", True),
        )
        return _ok({"message_id": msg.id, "saved_at": str(fp)}, "File created and sent")
    except Exception as e:
        return _err(str(e))


async def tool_send_inline_sticker(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a sticker by its file_id / document reference.
    params: target, sticker_id (document id from sticker pack), reply_to?
    Alternatively set params: target, sticker_emoji, pack_short_name
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        if params.get("sticker_id"):
            doc = await client.get_input_entity(int(params["sticker_id"]))
            msg = await client.send_file(entity, doc)
        else:
            # search sticker set by short name
            ss = await client(tlfn.messages.GetStickerSetRequest(
                stickerset=tl.InputStickerSetShortName(short_name=params["pack_short_name"]),
                hash=0,
            ))
            emoji = params.get("sticker_emoji", "")
            sticker = next(
                (s for s, d in zip(ss.packs, ss.documents)
                 if emoji in (s.emoticon if hasattr(s, "emoticon") else "")),
                ss.documents[0],
            )
            msg = await client.send_file(entity, sticker, reply_to=params.get("reply_to"))
        return _ok({"message_id": msg.id}, "Sticker sent")
    except Exception as e:
        return _err(str(e))


async def tool_send_poll(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a poll to a chat.
    params: target, question, options (list[str]), anonymous? (bool),
            quiz? (bool), correct_option? (int, 0-indexed, for quiz),
            explanation? (str)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        answers = [tl.PollAnswer(text=o, option=str(i).encode()) for i, o in enumerate(params["options"])]
        poll = tl.Poll(
            id=0,
            question=params["question"],
            answers=answers,
            public_voters=not params.get("anonymous", True),
            quiz=params.get("quiz", False),
        )
        media = tl.InputMediaPoll(
            poll=poll,
            correct_answers=[str(params["correct_option"]).encode()] if params.get("correct_option") is not None else None,
            solution=params.get("explanation"),
            solution_entities=[] if params.get("explanation") else None,
        )
        msg = await client(tlfn.messages.SendMediaRequest(peer=entity, media=media, message="", random_id=int(time.time() * 1000)))
        return _ok({"message_id": msg.updates[0].id if hasattr(msg, "updates") else "sent"}, "Poll sent")
    except Exception as e:
        return _err(str(e))


async def tool_send_location(client: TelegramClient, params: Dict) -> Dict:
    """
    Send a geographic location.
    params: target, lat (float), lon (float), title? (venue title),
            address? (str), live_period? (seconds, for live location)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        if params.get("title"):
            geo = tl.InputMediaVenue(
                geo_point=tl.InputGeoPoint(lat=float(params["lat"]), long=float(params["lon"]), accuracy_radius=0),
                title=params["title"],
                address=params.get("address", ""),
                provider="",
                venue_id="",
                venue_type="",
            )
        elif params.get("live_period"):
            geo = tl.InputMediaGeoLive(
                geo_point=tl.InputGeoPoint(lat=float(params["lat"]), long=float(params["lon"]), accuracy_radius=0),
                period=int(params["live_period"]),
            )
        else:
            geo = tl.InputMediaGeoPoint(
                geo_point=tl.InputGeoPoint(lat=float(params["lat"]), long=float(params["lon"]), accuracy_radius=0)
            )
        msg = await client(tlfn.messages.SendMediaRequest(peer=entity, media=geo, message="", random_id=int(time.time() * 1000)))
        return _ok(msg="Location sent")
    except Exception as e:
        return _err(str(e))


async def tool_send_contact(client: TelegramClient, params: Dict) -> Dict:
    """
    Share a contact card.
    params: target, phone, first_name, last_name?, user_id? (int)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        media = tl.InputMediaContact(
            phone_number=params["phone"],
            first_name=params["first_name"],
            last_name=params.get("last_name", ""),
            vcard="",
        )
        await client(tlfn.messages.SendMediaRequest(peer=entity, media=media, message="", random_id=int(time.time() * 1000)))
        return _ok(msg="Contact sent")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 3. CHATS & DIALOGS
# ─────────────────────────────────────────────────────────────────────────────

async def tool_get_dialogs(client: TelegramClient, params: Dict) -> Dict:
    """
    List recent dialogs (chats, groups, channels, DMs).
    params: limit? (int, default 30), folder? (0=all,1=archived)
    """
    try:
        dialogs = await client.get_dialogs(
            limit=int(params.get("limit", 30)),
            folder=int(params.get("folder", 0)),
        )
        result = []
        for d in dialogs:
            result.append({
                "id":        d.id,
                "name":      d.name,
                "type":      type(d.entity).__name__,
                "unread":    d.unread_count,
                "username":  getattr(d.entity, "username", None),
                "is_pinned": d.pinned,
            })
        return _ok(result)
    except Exception as e:
        return _err(str(e))


async def tool_create_group(client: TelegramClient, params: Dict) -> Dict:
    """
    Create a new private group.
    params: title, users (list of usernames/ids to add)
    """
    try:
        users = [await _resolve(client, str(u)) for u in params["users"]]
        result = await client(CreateChatRequest(users=users, title=params["title"]))
        chat = result.chats[0]
        return _ok({"chat_id": chat.id, "title": chat.title}, "Group created")
    except Exception as e:
        return _err(str(e))


async def tool_create_channel(client: TelegramClient, params: Dict) -> Dict:
    """
    Create a channel or supergroup.
    params: title, about? (str), megagroup? (bool=True for supergroup, False=channel)
    """
    try:
        result = await client(CreateChannelRequest(
            title=params["title"],
            about=params.get("about", ""),
            megagroup=params.get("megagroup", True),
        ))
        ch = result.chats[0]
        return _ok({"channel_id": ch.id, "title": ch.title, "access_hash": ch.access_hash})
    except Exception as e:
        return _err(str(e))


async def tool_join_chat(client: TelegramClient, params: Dict) -> Dict:
    """
    Join a public channel / supergroup by username or invite link.
    params: target (username like @channel or t.me/joinchat/xxx)
    """
    try:
        if "joinchat" in str(params["target"]) or "+" in str(params["target"]):
            link = params["target"].split("/")[-1].lstrip("+")
            await client(tlfn.messages.ImportChatInviteRequest(hash=link))
        else:
            entity = await _resolve(client, str(params["target"]))
            await client(JoinChannelRequest(entity))
        return _ok(msg="Joined successfully")
    except Exception as e:
        return _err(str(e))


async def tool_leave_chat(client: TelegramClient, params: Dict) -> Dict:
    """
    Leave a group or channel.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        if hasattr(entity, "megagroup") or hasattr(entity, "broadcast"):
            await client(LeaveChannelRequest(entity))
        else:
            await client(tlfn.messages.DeleteChatUserRequest(chat_id=entity.id, user_id=tl.InputUserSelf()))
        return _ok(msg="Left chat")
    except Exception as e:
        return _err(str(e))


async def tool_invite_to_chat(client: TelegramClient, params: Dict) -> Dict:
    """
    Invite users to a group / channel.
    params: target (group/channel), users (list of usernames/ids)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        users = [await _resolve(client, str(u)) for u in params["users"]]
        if hasattr(entity, "megagroup") or hasattr(entity, "broadcast"):
            await client(InviteToChannelRequest(channel=entity, users=users))
        else:
            for u in users:
                await client(tlfn.messages.AddChatUserRequest(chat_id=entity.id, user_id=u, fwd_limit=50))
        return _ok(msg=f"Invited {len(users)} user(s)")
    except Exception as e:
        return _err(str(e))


async def tool_kick_user(client: TelegramClient, params: Dict) -> Dict:
    """
    Kick (ban then unban) a user from a supergroup/channel.
    params: target, user
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        user   = await _resolve(client, str(params["user"]))
        banned_rights = ChatBannedRights(
            until_date=None, view_messages=True,
            send_messages=True, send_media=True,
            send_stickers=True, send_gifs=True,
            send_games=True, send_inline=True,
            embed_links=True,
        )
        await client(EditBannedRequest(channel=entity, participant=user, banned_rights=banned_rights))
        # unban to just kick (not permanent ban)
        clean_rights = ChatBannedRights(until_date=None, view_messages=False)
        await client(EditBannedRequest(channel=entity, participant=user, banned_rights=clean_rights))
        return _ok(msg="User kicked")
    except Exception as e:
        return _err(str(e))


async def tool_promote_admin(client: TelegramClient, params: Dict) -> Dict:
    """
    Promote a user to admin in a supergroup/channel.
    params: target, user, title? (str), change_info?(bool), post_messages?(bool),
            edit_messages?(bool), delete_messages?(bool), ban_users?(bool),
            invite_users?(bool), pin_messages?(bool), add_admins?(bool)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        user   = await _resolve(client, str(params["user"]))
        rights = ChatAdminRights(
            change_info=params.get("change_info", False),
            post_messages=params.get("post_messages", False),
            edit_messages=params.get("edit_messages", False),
            delete_messages=params.get("delete_messages", True),
            ban_users=params.get("ban_users", False),
            invite_users=params.get("invite_users", True),
            pin_messages=params.get("pin_messages", False),
            add_admins=params.get("add_admins", False),
            anonymous=params.get("anonymous", False),
            manage_call=params.get("manage_call", False),
            manage_topics=params.get("manage_topics", False),
        )
        await client(EditAdminRequest(
            channel=entity,
            user_id=user,
            admin_rights=rights,
            rank=params.get("title", "Admin"),
        ))
        return _ok(msg="Admin rights granted")
    except Exception as e:
        return _err(str(e))


async def tool_get_chat_members(client: TelegramClient, params: Dict) -> Dict:
    """
    Get members of a group or channel.
    params: target, limit? (int, default 100), filter? ('all'|'admins'|'bots'|'kicked'|'banned')
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        filter_map = {
            "admins":  tl.ChannelParticipantsAdmins(),
            "bots":    tl.ChannelParticipantsBots(),
            "kicked":  tl.ChannelParticipantsKicked(q=""),
            "banned":  tl.ChannelParticipantsBanned(q=""),
        }
        f = filter_map.get(params.get("filter", "all"), tl.ChannelParticipantsSearch(q=""))
        participants = await client.get_participants(entity, limit=int(params.get("limit", 100)), filter=f)
        result = []
        for p in participants:
            result.append({
                "id":         p.id,
                "username":   p.username,
                "first_name": p.first_name,
                "last_name":  getattr(p, "last_name", None),
                "bot":        p.bot,
            })
        return _ok(result)
    except Exception as e:
        return _err(str(e))


async def tool_get_invite_link(client: TelegramClient, params: Dict) -> Dict:
    """
    Export / get the invite link for a group or channel.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        result = await client(tlfn.messages.ExportChatInviteRequest(peer=entity))
        return _ok({"link": result.link})
    except Exception as e:
        return _err(str(e))


async def tool_edit_chat_title(client: TelegramClient, params: Dict) -> Dict:
    """
    Change the title of a group or channel.
    params: target, title
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(EditTitleRequest(channel=entity, title=params["title"]))
        return _ok(msg="Title updated")
    except Exception as e:
        return _err(str(e))


async def tool_edit_chat_description(client: TelegramClient, params: Dict) -> Dict:
    """
    Change the description / about of a group or channel.
    params: target, description
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(tlfn.messages.EditChatAboutRequest(peer=entity, about=params["description"]))
        return _ok(msg="Description updated")
    except Exception as e:
        return _err(str(e))


async def tool_set_slow_mode(client: TelegramClient, params: Dict) -> Dict:
    """
    Set slow mode seconds in a supergroup (0 to disable).
    params: target, seconds (int)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(tlfn.channels.ToggleSlowModeRequest(channel=entity, seconds=int(params["seconds"])))
        return _ok(msg=f"Slow mode set to {params['seconds']}s")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 4. USER INFO & CONTACTS
# ─────────────────────────────────────────────────────────────────────────────

async def tool_get_user_info(client: TelegramClient, params: Dict) -> Dict:
    """
    Get detailed info about a user.
    params: target (username / id / phone)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        full   = await client(GetFullUserRequest(id=entity))
        u = full.users[0]
        return _ok({
            "id":          u.id,
            "username":    u.username,
            "first_name":  u.first_name,
            "last_name":   getattr(u, "last_name", None),
            "phone":       getattr(u, "phone", None),
            "bio":         full.full_user.about,
            "bot":         u.bot,
            "verified":    getattr(u, "verified", False),
            "premium":     getattr(u, "premium", False),
            "common_chats": full.full_user.common_chats_count,
        })
    except Exception as e:
        return _err(str(e))


async def tool_get_profile_photos(client: TelegramClient, params: Dict) -> Dict:
    """
    List profile photo metadata for a user.
    params: target, limit? (int, default 5), download? (bool, default False)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        photos = await client.get_profile_photos(entity, limit=int(params.get("limit", 5)))
        result = [{"id": p.id, "date": str(p.date), "sizes": len(p.sizes)} for p in photos]
        if params.get("download"):
            for i, p in enumerate(photos):
                path = await client.download_profile_photo(entity, file=str(_DOWNLOADS_DIR / f"pfp_{entity.id}_{i}.jpg"))
                result[i]["saved_to"] = str(path)
        return _ok(result)
    except Exception as e:
        return _err(str(e))


async def tool_get_contacts(client: TelegramClient, params: Dict) -> Dict:
    """Get all saved contacts. params: (none required)"""
    try:
        contacts = await client(tlfn.contacts.GetContactsRequest(hash=0))
        result = []
        for u in contacts.users:
            result.append({
                "id":         u.id,
                "username":   u.username,
                "first_name": u.first_name,
                "last_name":  getattr(u, "last_name", None),
                "phone":      getattr(u, "phone", None),
            })
        return _ok(result)
    except Exception as e:
        return _err(str(e))


async def tool_add_contact(client: TelegramClient, params: Dict) -> Dict:
    """
    Add someone to contacts.
    params: phone, first_name, last_name?, add_phone_privacy_exception? (bool)
    """
    try:
        await client(AddContactRequest(
            phone=params["phone"],
            first_name=params["first_name"],
            last_name=params.get("last_name", ""),
            add_phone_privacy_exception=params.get("add_phone_privacy_exception", False),
        ))
        return _ok(msg="Contact added")
    except Exception as e:
        return _err(str(e))


async def tool_delete_contact(client: TelegramClient, params: Dict) -> Dict:
    """
    Delete a contact.
    params: target (username / id)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(DeleteContactsRequest(id=[entity]))
        return _ok(msg="Contact deleted")
    except Exception as e:
        return _err(str(e))


async def tool_block_user(client: TelegramClient, params: Dict) -> Dict:
    """Block a user. params: target"""
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(BlockRequest(id=entity))
        return _ok(msg="User blocked")
    except Exception as e:
        return _err(str(e))


async def tool_unblock_user(client: TelegramClient, params: Dict) -> Dict:
    """Unblock a user. params: target"""
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(UnblockRequest(id=entity))
        return _ok(msg="User unblocked")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 5. SELF / ACCOUNT
# ─────────────────────────────────────────────────────────────────────────────

async def tool_get_me(client: TelegramClient, params: Dict) -> Dict:
    """Get Zara's own account info. params: (none)"""
    try:
        me = await client.get_me()
        return _ok({
            "id":         me.id,
            "username":   me.username,
            "first_name": me.first_name,
            "last_name":  getattr(me, "last_name", None),
            "phone":      me.phone,
            "premium":    getattr(me, "premium", False),
        })
    except Exception as e:
        return _err(str(e))


async def tool_update_profile(client: TelegramClient, params: Dict) -> Dict:
    """
    Update Zara's own profile name / bio.
    params: first_name?, last_name?, about? (bio)
    """
    try:
        await client(tlfn.account.UpdateProfileRequest(
            first_name=params.get("first_name", ""),
            last_name=params.get("last_name", ""),
            about=params.get("about", ""),
        ))
        return _ok(msg="Profile updated")
    except Exception as e:
        return _err(str(e))


async def tool_update_username(client: TelegramClient, params: Dict) -> Dict:
    """
    Change Zara's own Telegram username.
    params: username (str, without @)
    """
    try:
        await client(tlfn.account.UpdateUsernameRequest(username=params["username"]))
        return _ok(msg=f"Username set to @{params['username']}")
    except Exception as e:
        return _err(str(e))


async def tool_set_profile_photo(client: TelegramClient, params: Dict) -> Dict:
    """
    Set Zara's profile photo.
    params: file_path (local image path)
    """
    try:
        fp = Path(params["file_path"]).expanduser()
        uploaded = await client.upload_file(str(fp))
        await client(UploadProfilePhotoRequest(file=tl.InputFile(
            id=uploaded.id, parts=uploaded.parts, name=fp.name, md5_checksum=uploaded.md5_checksum
        )))
        return _ok(msg="Profile photo updated")
    except Exception as e:
        return _err(str(e))


async def tool_get_notifications(client: TelegramClient, params: Dict) -> Dict:
    """
    Get current notification settings for a peer.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        settings = await client(tlfn.account.GetNotifySettingsRequest(
            peer=tl.InputNotifyPeer(peer=entity)
        ))
        return _ok({
            "muted": settings.mute_until is not None and settings.mute_until > int(time.time()),
            "sound": settings.sound,
            "show_previews": settings.show_previews,
        })
    except Exception as e:
        return _err(str(e))


async def tool_mute_chat(client: TelegramClient, params: Dict) -> Dict:
    """
    Mute or unmute a chat.
    params: target, mute (bool), until_ts? (unix epoch, default=forever)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        mute_until = int(params.get("until_ts", 2147483647)) if params.get("mute", True) else 0
        await client(tlfn.account.UpdateNotifySettingsRequest(
            peer=tl.InputNotifyPeer(peer=entity),
            settings=tl.InputPeerNotifySettings(mute_until=mute_until),
        ))
        return _ok(msg="Notification setting updated")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 6. STICKER PACKS
# ─────────────────────────────────────────────────────────────────────────────

async def tool_get_sticker_set(client: TelegramClient, params: Dict) -> Dict:
    """
    Get all stickers in a sticker pack.
    params: short_name (e.g. 'HotCherry')
    """
    try:
        ss = await client(tlfn.messages.GetStickerSetRequest(
            stickerset=tl.InputStickerSetShortName(short_name=params["short_name"]),
            hash=0,
        ))
        result = [{"id": d.id, "emoji": getattr(p, "emoticon", "?"), "mime": d.mime_type}
                  for d, p in zip(ss.documents, ss.packs)] if ss.packs else [
            {"id": d.id, "mime": d.mime_type} for d in ss.documents
        ]
        return _ok(result)
    except Exception as e:
        return _err(str(e))


async def tool_get_my_sticker_sets(client: TelegramClient, params: Dict) -> Dict:
    """List all sticker sets saved to the account. params: (none)"""
    try:
        ss = await client(tlfn.messages.GetAllStickersRequest(hash=0))
        return _ok([{"id": s.id, "title": s.title, "short_name": s.short_name} for s in ss.sets])
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 7. INLINE BOTS
# ─────────────────────────────────────────────────────────────────────────────

async def tool_inline_query(client: TelegramClient, params: Dict) -> Dict:
    """
    Send an inline bot query and return results.
    params: bot (username), query (str), offset? (str)
    """
    try:
        bot    = await _resolve(client, str(params["bot"]))
        result = await client(tlfn.messages.GetInlineBotResultsRequest(
            bot=bot, peer=tl.InputPeerEmpty(), query=params["query"],
            offset=params.get("offset", ""),
        ))
        items = []
        for r in result.results[:10]:
            items.append({
                "id":    r.id,
                "type":  r.type,
                "title": getattr(r, "title", ""),
                "desc":  getattr(r, "description", ""),
            })
        return _ok(items)
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 8. SCHEDULED MESSAGES
# ─────────────────────────────────────────────────────────────────────────────

async def tool_get_scheduled_messages(client: TelegramClient, params: Dict) -> Dict:
    """
    Get all scheduled messages in a chat.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        msgs = await client(tlfn.messages.GetScheduledHistoryRequest(peer=entity, hash=0))
        return _ok([_fmt_msg(m) for m in msgs.messages])
    except Exception as e:
        return _err(str(e))


async def tool_delete_scheduled_message(client: TelegramClient, params: Dict) -> Dict:
    """
    Delete a scheduled message.
    params: target, message_id (int)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client(tlfn.messages.DeleteScheduledMessagesRequest(
            peer=entity, id=[int(params["message_id"])]
        ))
        return _ok(msg="Scheduled message deleted")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 9. TOPIC / FORUM THREADS (Telegram Forum Groups)
# ─────────────────────────────────────────────────────────────────────────────

async def tool_create_topic(client: TelegramClient, params: Dict) -> Dict:
    """
    Create a topic/thread in a forum supergroup.
    params: target, title, icon_emoji_id? (int)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        result = await client(tlfn.channels.CreateForumTopicRequest(
            channel=entity,
            title=params["title"],
            icon_emoji_id=params.get("icon_emoji_id"),
            random_id=int(time.time() * 1000),
        ))
        return _ok({"topic_id": result.updates[0].id if hasattr(result, "updates") else "created"}, "Topic created")
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 10. DYNAMIC TOOL FACTORY
# ─────────────────────────────────────────────────────────────────────────────

_RUNTIME_TOOLS: Dict[str, Dict] = {}


def _load_custom_tools() -> Dict:
    if _CUSTOM_TOOLS_FILE.exists():
        try:
            return json.loads(_CUSTOM_TOOLS_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_custom_tools(tools: Dict):
    _CUSTOM_TOOLS_FILE.write_text(json.dumps(tools, indent=2))


async def tool_create_tool(client: TelegramClient, params: Dict) -> Dict:
    """
    !! Meta-tool: create a NEW tool at runtime and register it.
    Zara can define its own tools without restarting.

    params:
      name        (str)  — unique tool name, e.g. 'remind_me'
      description (str)  — what the tool does (shown to the LLM)
      code        (str)  — Python async function body. Receives (client, params).
                           Must return a dict. Use _ok() / _err() helpers.
      persist     (bool) — save to disk so it survives restarts (default True)

    Example code:
      \"\"\"
      target = params['target']
      text   = params['text']
      return await tool_send_message(client, {'target': target, 'text': text})
      \"\"\"
    """
    try:
        name = params["name"].strip()
        if not name.isidentifier():
            return _err("Tool name must be a valid Python identifier")
        code = params["code"]
        desc = params.get("description", "Custom tool")
        # Build and compile the function
        src = f"async def _{name}(client, params):\n"
        for line in code.splitlines():
            src += f"    {line}\n"
        globs = {
            "tool_send_message":     tool_send_message,
            "tool_send_file":        tool_send_file,
            "tool_get_messages":     tool_get_messages,
            "tool_get_dialogs":      tool_get_dialogs,
            "_ok": _ok, "_err": _err, "_resolve": _resolve,
            "asyncio": asyncio, "Path": Path, "json": json,
            "datetime": datetime, "time": time,
        }
        exec(compile(src, f"<tool:{name}>", "exec"), globs)
        fn = globs[f"_{name}"]
        _RUNTIME_TOOLS[name] = {"fn": fn, "description": desc, "code": code}
        if params.get("persist", True):
            stored = _load_custom_tools()
            stored[name] = {"description": desc, "code": code}
            _save_custom_tools(stored)
        return _ok({"name": name}, f"Tool '{name}' created and registered")
    except Exception as e:
        return _err(str(e))


async def tool_list_tools(client: TelegramClient, params: Dict) -> Dict:
    """List all registered tools (built-in + custom). params: (none)"""
    builtins  = [k for k in _TOOL_REGISTRY.keys()]
    custom    = list(_RUNTIME_TOOLS.keys())
    return _ok({"builtin": builtins, "custom": custom, "total": len(builtins) + len(custom)})


async def tool_delete_tool(client: TelegramClient, params: Dict) -> Dict:
    """
    Delete a previously created custom tool.
    params: name (str)
    """
    name = params["name"]
    if name in _RUNTIME_TOOLS:
        del _RUNTIME_TOOLS[name]
    stored = _load_custom_tools()
    if name in stored:
        del stored[name]
        _save_custom_tools(stored)
        return _ok(msg=f"Tool '{name}' deleted")
    return _err(f"Tool '{name}' not found in custom tools")


async def tool_call_custom_tool(client: TelegramClient, params: Dict) -> Dict:
    """
    Execute a named custom tool.
    params: name (str), **tool_params (any params the tool needs)
    """
    name = params.pop("name")
    if name not in _RUNTIME_TOOLS:
        return _err(f"No custom tool named '{name}'")
    try:
        return await _RUNTIME_TOOLS[name]["fn"](client, params)
    except Exception as e:
        return _err(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 11. UTILITY
# ─────────────────────────────────────────────────────────────────────────────

async def tool_resolve_entity(client: TelegramClient, params: Dict) -> Dict:
    """
    Resolve any username / phone / invite link to its full entity info.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        return _ok({
            "id":       entity.id,
            "type":     type(entity).__name__,
            "username": getattr(entity, "username", None),
            "title":    getattr(entity, "title", None) or getattr(entity, "first_name", None),
        })
    except Exception as e:
        return _err(str(e))


async def tool_mark_as_read(client: TelegramClient, params: Dict) -> Dict:
    """
    Mark all messages in a chat as read.
    params: target, max_id? (int, mark up to this id)
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        await client.send_read_acknowledge(entity, max_id=params.get("max_id"))
        return _ok(msg="Marked as read")
    except Exception as e:
        return _err(str(e))


async def tool_get_common_chats(client: TelegramClient, params: Dict) -> Dict:
    """
    Get chats that Zara and a user share.
    params: target
    """
    try:
        entity = await _resolve(client, str(params["target"]))
        result = await client(tlfn.messages.GetCommonChatsRequest(user_id=entity, max_id=0, limit=100))
        return _ok([{"id": c.id, "title": getattr(c, "title", "?")} for c in result.chats])
    except Exception as e:
        return _err(str(e))


async def tool_archive_chat(client: TelegramClient, params: Dict) -> Dict:
    """
    Archive or unarchive a chat.
    params: target, archive (bool, default True)
    """
    try:
        entity   = await _resolve(client, str(params["target"]))
        folder   = 1 if params.get("archive", True) else 0
        await client(tlfn.folders.EditPeerFoldersRequest(
            folder_peers=[tl.InputFolderPeer(peer=entity, folder_id=folder)]
        ))
        return _ok(msg="Chat archived" if folder else "Chat unarchived")
    except Exception as e:
        return _err(str(e))


async def tool_gbrain_cmd(client: TelegramClient, params: Dict) -> Dict:
    """
    Execute any GBrain command on the Postgres-native personal knowledge brain.
    params:
      command (str) — e.g. "query 'Who is Garry Tan?'" or "stats" or "list" or "doctor"
    """
    try:
        import subprocess
        import shlex
        import os
        import asyncio
        
        cmd_str = params.get("command", "").strip()
        if not cmd_str:
            return _err("Command string is required")
            
        bun_path = r"C:\Users\Owner\.bun\bin\bun.exe"
        cli_path = r"c:\Users\Owner\files\gbrain\src\cli.ts"
        
        full_cmd = f'"{bun_path}" run "{cli_path}" {cmd_str}'
        
        def run_sync():
            return subprocess.run(
                full_cmd,
                shell=True,
                capture_output=True,
                text=True,
                cwd=r"c:\Users\Owner\files\gbrain"
            )
            
        res = await asyncio.to_thread(run_sync)
        if res.returncode == 0:
            return _ok(data=res.stdout.strip(), msg="success")
        else:
            return _err(f"GBrain returned error ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
            
    except Exception as e:
        return _err(str(e))


async def tool_read_file(client: TelegramClient, params: Dict) -> str:
    """
    Read the content of a local file.
    params: path (str), start_line? (int), end_line? (int)
    """
    path = str(params.get("path", "")).strip()
    start = params.get("start_line")
    end = params.get("end_line")
    if not path:
        return "❌ No path provided"
    path = os.path.expanduser(path)
    from core.security import is_path_safe
    if not is_path_safe(path):
        return "❌ Path not in allowed directories"
    if not os.path.exists(path):
        return f"❌ File not found: {path}"
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        total = len(lines)
        start_idx = int(start) - 1 if start else 0
        end_idx = int(end) if end else total
        
        start_idx = max(0, min(start_idx, total))
        end_idx = max(0, min(end_idx, total))
        
        subset = lines[start_idx:end_idx]
        content = "\n".join(subset)
        return f"📄 File: {Path(path).name} (lines {start_idx+1} to {end_idx} of {total}):\n```\n{content}\n```"
    except Exception as e:
        return f"❌ Read failed: {e}"


async def tool_write_file(client: TelegramClient, params: Dict) -> str:
    """
    Write (or overwrite) a local file with text content.
    params: path (str), content (str)
    """
    path = str(params.get("path", "")).strip()
    content = str(params.get("content", ""))
    if not path:
        return "❌ No path provided"
    path = os.path.expanduser(path)
    from core.security import is_path_safe
    if not is_path_safe(path):
        return "❌ Path not in allowed directories"
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content, encoding="utf-8")
        return f"✅ Successfully wrote {len(content)} characters to {Path(path).name}"
    except Exception as e:
        return f"❌ Write failed: {e}"


async def tool_replace_file_content(client: TelegramClient, params: Dict) -> str:
    """
    Search and replace content in a file.
    params: path (str), target (str), replacement (str)
    """
    path = str(params.get("path", "")).strip()
    target = params.get("target", "")
    replacement = params.get("replacement", "")
    if not path:
        return "❌ No path provided"
    path = os.path.expanduser(path)
    from core.security import is_path_safe
    if not is_path_safe(path):
        return "❌ Path not in allowed directories"
    if not os.path.exists(path):
        return f"❌ File not found: {path}"
    try:
        file_path = Path(path)
        orig = file_path.read_text(encoding="utf-8")
        if target not in orig:
            return f"❌ Target content not found in {file_path.name}"
        new_content = orig.replace(target, replacement, 1)
        file_path.write_text(new_content, encoding="utf-8")
        return f"✅ Successfully replaced target content in {file_path.name}"
    except Exception as e:
        return f"❌ Edit failed: {e}"


async def tool_run_terminal_command(client: TelegramClient, params: Dict) -> str:
    """
    Run a shell/bash command natively on the Termux phone.
    params: command (str), timeout? (int)
    """
    command = str(params.get("command", "")).strip()
    timeout = int(params.get("timeout", 30))
    if not command:
        return "❌ No command provided"
    from core.security import sanitize_command
    if not sanitize_command(command):
        return "❌ Command rejected by security checks"
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")
            exit_code = proc.returncode
            
            from core.config import MAX_OUTPUT_LENGTH
            output = stdout_str or ""
            if stderr_str:
                output += f"\n[stderr]\n{stderr_str}"
            if len(output) > MAX_OUTPUT_LENGTH:
                output = output[:MAX_OUTPUT_LENGTH] + "\n...(truncated)"
            return f"🐚 Exit {exit_code}:\n```\n{output or '(no output)'}\n```"
        except asyncio.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            return f"❌ Command timed out after {timeout} seconds"
    except Exception as e:
        return f"❌ Execution failed: {e}"


async def tool_web_search(client: TelegramClient, params: Dict) -> str:
    """
    Perform a Google/web search and get top results.
    params: query (str), max_results? (int)
    """
    query = str(params.get("query", "")).strip()
    max_results = int(params.get("max_results", 4))
    if not query:
        return "❌ No query provided"
    try:
        from utils.web_utils import web_search
        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(None, web_search, query, max_results)
        return res
    except Exception as e:
        return f"❌ Web search failed: {e}"


async def tool_web_fetch(client: TelegramClient, params: Dict) -> str:
    """
    Fetch and read any URL, converting it to clean, readable markdown/text.
    params: url (str)
    """
    url = str(params.get("url", "")).strip()
    if not url:
        return "❌ No URL provided"
    try:
        from utils.web_utils import web_fetch
        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(None, web_fetch, url, "Research query")
        return res
    except Exception as e:
        return f"❌ Web fetch failed: {e}"


async def tool_list_directory(client: TelegramClient, params: Dict) -> str:
    """
    List the contents of a directory.
    params: path? (str)
    """
    path = str(params.get("path", os.path.expanduser("~"))).strip()
    from core.security import is_path_safe
    if not is_path_safe(path):
        return "❌ Path not allowed"
    if not os.path.isdir(path):
        return f"❌ Not a directory: {path}"
    try:
        entries = sorted(os.listdir(path))
        lines = []
        for entry in entries:
            full = os.path.join(path, entry)
            ext = "📁 " if os.path.isdir(full) else "📄 "
            lines.append(f"{ext}{entry}")
        return f"📂 {path}:\n" + "\n".join(lines)
    except Exception as e:
        return f"❌ List error: {e}"


async def tool_find_files(client: TelegramClient, params: Dict) -> str:
    """
    Find files matching a pattern under a path.
    params: path? (str), pattern (str), max_results? (int)
    """
    import fnmatch
    root = str(params.get("path", os.path.expanduser("~"))).strip()
    pattern = str(params.get("pattern", "*")).strip()
    limit = int(params.get("max_results", 50))
    from core.security import is_path_safe
    if not is_path_safe(root):
        return "❌ Path not allowed"
    matches = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fname in filenames:
                if fnmatch.fnmatch(fname, pattern):
                    full = os.path.join(dirpath, fname)
                    try:
                        size = os.path.getsize(full)
                        matches.append(f"📄 {full} ({size:,}B)")
                    except Exception:
                        matches.append(f"📄 {full}")
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break
    except Exception as e:
        return f"❌ Find error: {e}"
    if not matches:
        return f"🔍 No files matching `{pattern}` under `{root}`"
    return f"🔍 Found {len(matches)} file(s):\n" + "\n".join(matches)


# ─────────────────────────────────────────────────────────────────────────────
# Master registry
# ─────────────────────────────────────────────────────────────────────────────

_TOOL_REGISTRY: Dict[str, Dict] = {
    # Coder & Web Explorer
    "read_file":                 {"fn": tool_read_file,                "description": tool_read_file.__doc__},
    "write_file":                {"fn": tool_write_file,               "description": tool_write_file.__doc__},
    "replace_file_content":      {"fn": tool_replace_file_content,     "description": tool_replace_file_content.__doc__},
    "run_terminal_command":      {"fn": tool_run_terminal_command,     "description": tool_run_terminal_command.__doc__},
    "web_search":                {"fn": tool_web_search,               "description": tool_web_search.__doc__},
    "web_fetch":                 {"fn": tool_web_fetch,                "description": tool_web_fetch.__doc__},
    "list_directory":            {"fn": tool_list_directory,           "description": tool_list_directory.__doc__},
    "find_files":                {"fn": tool_find_files,               "description": tool_find_files.__doc__},
    # Messaging
    "send_message":              {"fn": tool_send_message,             "description": tool_send_message.__doc__},
    "edit_message":              {"fn": tool_edit_message,             "description": tool_edit_message.__doc__},
    "delete_messages":           {"fn": tool_delete_messages,          "description": tool_delete_messages.__doc__},
    "forward_messages":          {"fn": tool_forward_messages,         "description": tool_forward_messages.__doc__},
    "pin_message":               {"fn": tool_pin_message,              "description": tool_pin_message.__doc__},
    "unpin_all_messages":        {"fn": tool_unpin_all_messages,       "description": tool_unpin_all_messages.__doc__},
    "get_messages":              {"fn": tool_get_messages,             "description": tool_get_messages.__doc__},
    "search_messages":           {"fn": tool_search_messages,          "description": tool_search_messages.__doc__},
    "set_typing":                {"fn": tool_set_typing,               "description": tool_set_typing.__doc__},
    "send_reaction":             {"fn": tool_send_reaction,            "description": tool_send_reaction.__doc__},
    "set_draft":                 {"fn": tool_set_draft,                "description": tool_set_draft.__doc__},
    # Media & Files
    "send_file":                 {"fn": tool_send_file,                "description": tool_send_file.__doc__},
    "send_photo":                {"fn": tool_send_photo,               "description": tool_send_photo.__doc__},
    "send_album":                {"fn": tool_send_album,               "description": tool_send_album.__doc__},
    "download_media":            {"fn": tool_download_media,           "description": tool_download_media.__doc__},
    "create_and_send_file":      {"fn": tool_create_and_send_file,     "description": tool_create_and_send_file.__doc__},
    "send_inline_sticker":       {"fn": tool_send_inline_sticker,      "description": tool_send_inline_sticker.__doc__},
    "send_poll":                 {"fn": tool_send_poll,                "description": tool_send_poll.__doc__},
    "send_location":             {"fn": tool_send_location,            "description": tool_send_location.__doc__},
    "send_contact":              {"fn": tool_send_contact,             "description": tool_send_contact.__doc__},
    # Chats & Dialogs
    "get_dialogs":               {"fn": tool_get_dialogs,              "description": tool_get_dialogs.__doc__},
    "create_group":              {"fn": tool_create_group,             "description": tool_create_group.__doc__},
    "create_channel":            {"fn": tool_create_channel,           "description": tool_create_channel.__doc__},
    "join_chat":                 {"fn": tool_join_chat,                "description": tool_join_chat.__doc__},
    "leave_chat":                {"fn": tool_leave_chat,               "description": tool_leave_chat.__doc__},
    "invite_to_chat":            {"fn": tool_invite_to_chat,           "description": tool_invite_to_chat.__doc__},
    "kick_user":                 {"fn": tool_kick_user,                "description": tool_kick_user.__doc__},
    "promote_admin":             {"fn": tool_promote_admin,            "description": tool_promote_admin.__doc__},
    "get_chat_members":          {"fn": tool_get_chat_members,         "description": tool_get_chat_members.__doc__},
    "get_invite_link":           {"fn": tool_get_invite_link,          "description": tool_get_invite_link.__doc__},
    "edit_chat_title":           {"fn": tool_edit_chat_title,          "description": tool_edit_chat_title.__doc__},
    "edit_chat_description":     {"fn": tool_edit_chat_description,    "description": tool_edit_chat_description.__doc__},
    "set_slow_mode":             {"fn": tool_set_slow_mode,            "description": tool_set_slow_mode.__doc__},
    # User / Contacts
    "get_user_info":             {"fn": tool_get_user_info,            "description": tool_get_user_info.__doc__},
    "get_profile_photos":        {"fn": tool_get_profile_photos,       "description": tool_get_profile_photos.__doc__},
    "get_contacts":              {"fn": tool_get_contacts,             "description": tool_get_contacts.__doc__},
    "add_contact":               {"fn": tool_add_contact,              "description": tool_add_contact.__doc__},
    "delete_contact":            {"fn": tool_delete_contact,           "description": tool_delete_contact.__doc__},
    "block_user":                {"fn": tool_block_user,               "description": tool_block_user.__doc__},
    "unblock_user":              {"fn": tool_unblock_user,             "description": tool_unblock_user.__doc__},
    # Self / Account
    "get_me":                    {"fn": tool_get_me,                   "description": tool_get_me.__doc__},
    "update_profile":            {"fn": tool_update_profile,           "description": tool_update_profile.__doc__},
    "update_username":           {"fn": tool_update_username,          "description": tool_update_username.__doc__},
    "set_profile_photo":         {"fn": tool_set_profile_photo,        "description": tool_set_profile_photo.__doc__},
    "get_notifications":         {"fn": tool_get_notifications,        "description": tool_get_notifications.__doc__},
    "mute_chat":                 {"fn": tool_mute_chat,                "description": tool_mute_chat.__doc__},
    # Stickers
    "get_sticker_set":           {"fn": tool_get_sticker_set,          "description": tool_get_sticker_set.__doc__},
    "get_my_sticker_sets":       {"fn": tool_get_my_sticker_sets,      "description": tool_get_my_sticker_sets.__doc__},
    # Inline bots
    "inline_query":              {"fn": tool_inline_query,             "description": tool_inline_query.__doc__},
    # Scheduled
    "get_scheduled_messages":    {"fn": tool_get_scheduled_messages,   "description": tool_get_scheduled_messages.__doc__},
    "delete_scheduled_message":  {"fn": tool_delete_scheduled_message, "description": tool_delete_scheduled_message.__doc__},
    # Forum topics
    "create_topic":              {"fn": tool_create_topic,             "description": tool_create_topic.__doc__},
    # Utility
    "resolve_entity":            {"fn": tool_resolve_entity,           "description": tool_resolve_entity.__doc__},
    "mark_as_read":              {"fn": tool_mark_as_read,             "description": tool_mark_as_read.__doc__},
    "get_common_chats":          {"fn": tool_get_common_chats,         "description": tool_get_common_chats.__doc__},
    "archive_chat":              {"fn": tool_archive_chat,             "description": tool_archive_chat.__doc__},
    # Meta / dynamic tool engine
    "create_tool":               {"fn": tool_create_tool,              "description": tool_create_tool.__doc__},
    "list_tools":                {"fn": tool_list_tools,               "description": tool_list_tools.__doc__},
    "delete_tool":               {"fn": tool_delete_tool,              "description": tool_delete_tool.__doc__},
    "call_custom_tool":          {"fn": tool_call_custom_tool,         "description": tool_call_custom_tool.__doc__},
    "gbrain_cmd":                {"fn": tool_gbrain_cmd,               "description": tool_gbrain_cmd.__doc__},
}


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def register_telegram_tools(client: TelegramClient, registry: dict):
    """
    Merge all tools into agent.py's existing tool registry dict.

    Usage inside agent.py:
        from telegram_tools import register_telegram_tools
        register_telegram_tools(client, TOOLS)   # call after client is ready

    Each entry in 'registry' will be:
        registry[name] = {
            "fn": async_function,
            "description": str,
        }
    The 'fn' signature is always: async def fn(client, params) -> dict
    """
    # Restore persisted custom tools first
    stored = _load_custom_tools()
    for name, meta in stored.items():
        try:
            src = f"async def _{name}(client, params):\n"
            for line in meta["code"].splitlines():
                src += f"    {line}\n"
            globs = {
                "tool_send_message": tool_send_message,
                "tool_send_file":    tool_send_file,
                "tool_get_messages": tool_get_messages,
                "tool_get_dialogs":  tool_get_dialogs,
                "_ok": _ok, "_err": _err, "_resolve": _resolve,
                "asyncio": asyncio, "Path": Path, "json": json,
                "datetime": datetime, "time": time,
            }
            exec(compile(src, f"<tool:{name}>", "exec"), globs)
            _RUNTIME_TOOLS[name] = {"fn": globs[f"_{name}"], "description": meta["description"], "code": meta["code"]}
        except Exception as e:
            print(f"[telegram_tools] Failed to restore custom tool '{name}': {e}")

    # Wrap every fn to inject client
    for name, meta in _TOOL_REGISTRY.items():
        _fn = meta["fn"]
        async def _bound(params, _fn=_fn):
            return await _fn(client, params)
        registry[name] = {"fn": _bound, "description": meta["description"]}

    # Also register runtime (custom) tools
    def _make_bound(fn):
        async def _bound(params):
            return await fn(client, params)
        return _bound

    for name, meta in _RUNTIME_TOOLS.items():
        registry[name] = {"fn": _make_bound(meta["fn"]), "description": meta["description"]}

    # Patch create_tool / call_custom_tool so new tools also get bound
    original_create = registry["create_tool"]["fn"]
    async def _patched_create(params):
        result = await original_create(params)
        if result.get("status") == "ok" and result.get("data", {}).get("name"):
            n = result["data"]["name"]
            if n in _RUNTIME_TOOLS:
                registry[n] = {"fn": _make_bound(_RUNTIME_TOOLS[n]["fn"]), "description": _RUNTIME_TOOLS[n]["description"]}
        return result
    registry["create_tool"]["fn"] = _patched_create

    print(f"[telegram_tools] ✅ Registered {len(_TOOL_REGISTRY)} built-in + {len(_RUNTIME_TOOLS)} custom tools")
