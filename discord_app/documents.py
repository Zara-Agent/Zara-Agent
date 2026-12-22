"""Saving attachments and answering questions about documents."""

from __future__ import annotations

import asyncio
import os
from core.config import DATA_DIR
from pathlib import Path
from discord_app.messaging import _send
from discord_app.state import _state, logger


async def _save_attachments(message) -> list:
    """Download any file attachments on a message to the phone, return paths."""
    out = []
    atts = getattr(message, "attachments", None) or []
    stickers = getattr(message, "stickers", None) or []
    if not atts and not stickers:
        return out
    d = Path(DATA_DIR) / "discord_uploads"
    d.mkdir(parents=True, exist_ok=True)
    # Stickers are not attachments; save a still so she can see them.
    for st in stickers:
        try:
            fmt = str(getattr(st, "format", "")).rsplit(".", 1)[-1].lower()
            if fmt == "lottie":
                jp = d / f"{message.id}_sticker_{st.id}.json"
                await st.save(str(jp))
                from rlottie_python import LottieAnimation
                an = LottieAnimation.from_file(str(jp))
                p = d / f"{message.id}_sticker_{st.id}.png"
                an.save_frame(str(p), frame_num=max(
                    0, an.lottie_animation_get_totalframe() // 2))
                jp.unlink(missing_ok=True)
            else:
                p = d / f"{message.id}_sticker_{st.id}.{'gif' if fmt == 'gif' else 'png'}"
                await st.save(str(p))
            out.append(str(p))
        except Exception as e:  # noqa: BLE001
            logger.warning("sticker save failed: %s", e)
    for att in atts:
        try:
            safe = (att.filename or "file").replace("/", "_").replace("\\", "_")
            p = d / f"{message.id}_{safe}"
            await att.save(str(p))
            out.append(str(p))
        except Exception as e:  # noqa: BLE001
            logger.warning("attachment save failed: %s", e)
    return out


async def _handle_docs(channel, question: str, paths: list):
    """#docs flow: index uploaded documents locally (RAG), make the latest
    one the focus, then answer the question if one was included."""
    from core import doc_qa
    loop = asyncio.get_event_loop()
    lines, last_id = [], None
    for p in paths:
        try:
            r = await loop.run_in_executor(None, doc_qa.get_store().ingest, p)
            if r.get("ok"):
                last_id = r.get("doc_id")
                lines.append(f"📑 indexed **{r['name']}** ({r['chunks']} chunks)")
            else:
                lines.append(f"⚠️ couldn't index {os.path.basename(p)}: {r.get('error')}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"⚠️ error indexing {os.path.basename(p)}: {e}")
    if last_id:
        _state["last_doc_id"] = last_id  # latest upload = the focus
    msg = "\n".join(lines)
    if question:
        try:
            ans = await loop.run_in_executor(
                None, lambda: doc_qa.answer(question, doc_id=last_id))
            msg += "\n\n" + (ans or "(no answer)")
        except Exception as e:  # noqa: BLE001
            msg += f"\n\n⚠️ couldn't answer: {e}"
    else:
        msg += "\n\nAsk me anything about it 👇 (I'll focus on this file)"
    await _send(channel, msg)


async def _answer_latest_doc(channel, question: str):
    """Text-only question in #docs → answer from the latest indexed doc
    (falls back to all docs if none is focused yet)."""
    from core import doc_qa
    did = _state.get("last_doc_id")
    try:
        ans = await asyncio.get_event_loop().run_in_executor(
            None, lambda: doc_qa.answer(question, doc_id=did))
        await _send(channel, ans or "(no answer — drop a document here first)")
    except Exception as e:  # noqa: BLE001
        await _send(channel, f"⚠️ couldn't answer: {e}")
