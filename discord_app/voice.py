"""Text to speech and Discord voice messages."""

from __future__ import annotations

import asyncio
import discord
import os
import re
import subprocess
from core.config import DATA_DIR, DISCORD_TOKENS
from pathlib import Path
from discord_app.state import logger


# ── Text-to-speech (Hindi / Hinglish + English auto) ─────────────────────────
# Common romanized-Hindi function words. If the text is Latin script but
# peppered with these, it's Hinglish — so we use the Hindi neural voice, which
# reads it with a natural Indian accent instead of mangling it in en-US.
_HINGLISH_RE = re.compile(
    r"\b(hai|hain|ho|hu|hoon|hun|kya|kyu|kyun|nahi|nahin|naa|haan|accha|acha|"
    r"theek|thik|kar|karo|karna|karu|karungi|raha|rahi|rahe|tha|thi|the|tu|"
    r"tum|tujhe|tumhe|mera|meri|tera|teri|apna|apni|yaar|bhai|jaan|baby|kaise|"
    r"abhi|bas|chal|chalo|matlab|wala|wali|hoga|hogi|lo|le|de|dekh|sun|suno|"
    r"bata|batao|kuch|sab|phir|bhi|main|mujhe|kaun|kahan|kab|aur|par|toh|tabhi|"
    r"mat|jao|aao|aaja|milte|milenge|pyaar|dil|zindagi|thoda|bahut|sahi)\b",
    re.IGNORECASE)
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002300-\U000023FF\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F\U0000200D\U000024C2\U00002122\U00003030]+")


def _is_hindi(text: str) -> bool:
    if re.search(r"[ऀ-ॿ]", text):
        return True
    hits = len(_HINGLISH_RE.findall(text))
    words = max(1, len(re.findall(r"[A-Za-z]+", text)))
    return hits >= 2 or (hits / words) > 0.18


def _clean_for_tts(text: str) -> str:
    """Strip URLs, markdown and emoji so the voice doesn't read them aloud."""
    t = re.sub(r"https?://\S+", "", text or "")
    t = re.sub(r"`{1,3}", "", t)
    t = re.sub(r"[*_~#>|]", "", t)
    t = _EMOJI_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


async def _tts(text: str, out_path: Path) -> bool:
    """Synthesize text → OGG voice note. Uses the Hindi neural voice for
    Devanagari OR romanized Hinglish (much better Hindi pronunciation), else
    English; cleans markdown/emoji and tunes pace + bitrate for clarity."""
    clean = _clean_for_tts(text) or text
    # FRIDAY-style single English voice — she always speaks English (she still
    # understands Hindi via STT, she just replies in English). One voice, no
    # language detection → simpler + faster.
    voice = os.environ.get("VOICE_NAME", "en-IE-EmilyNeural")
    rate = os.environ.get("VOICE_RATE", "+0%")
    pitch = os.environ.get("VOICE_PITCH", "+0Hz")
    mp3 = out_path.with_suffix(".mp3")
    try:
        import edge_tts
        await edge_tts.Communicate(clean[:1500], voice, rate=rate, pitch=pitch).save(str(mp3))
    except Exception as e:  # noqa: BLE001
        logger.warning("tts edge-tts failed: %s", e)
        return False
    try:
        # ffmpeg transcode is blocking (up to 30s) — run it in a thread so it
        # never stalls the Discord event loop / heartbeat. Every other blocking
        # call in this file is offloaded the same way; this one was the last
        # sync call left directly on an async def.
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3), "-c:a", "libopus",
             "-b:a", "96k", str(out_path)], capture_output=True, timeout=30))
    except Exception:  # noqa: BLE001
        pass
    try:
        mp3.unlink(missing_ok=True)
    except Exception:
        pass
    return out_path.exists() and out_path.stat().st_size > 200


async def _send_voice_message(channel, ogg_path: Path) -> bool:
    """Send a native Discord VOICE MESSAGE (inline waveform + play button), not
    a plain file attachment. Needs the IS_VOICE_MESSAGE flag (1<<13) plus
    duration_secs + a waveform, which discord.File can't set — so we POST the
    raw multipart message with Zara's bot token."""
    import base64
    import json as _json
    import requests
    token = DISCORD_TOKENS.get("zara")
    if not token:
        return False
    loop = asyncio.get_event_loop()

    def _probe():
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", str(ogg_path)],
                capture_output=True, text=True, timeout=10)
            return float((r.stdout or "").strip() or 2.0)
        except Exception:  # noqa: BLE001
            return 2.0
    dur = await loop.run_in_executor(None, _probe)
    # Discord just needs a plausible 1–256-byte waveform; synthesize a wavy one.
    wf = bytes((30 + (i * 61) % 200) for i in range(48))
    payload = {"flags": 1 << 13, "attachments": [{
        "id": "0", "filename": "voice-message.ogg",
        "duration_secs": round(dur, 2),
        "waveform": base64.b64encode(wf).decode()}]}

    def _post():
        with open(ogg_path, "rb") as fh:
            return requests.post(
                f"https://discord.com/api/v10/channels/{channel.id}/messages",
                headers={"Authorization": f"Bot {token}", "User-Agent": "zara"},
                data={"payload_json": _json.dumps(payload)},
                files={"files[0]": ("voice-message.ogg", fh, "audio/ogg")},
                timeout=30)
    try:
        r = await loop.run_in_executor(None, _post)
        if r.status_code in (200, 201):
            return True
        logger.warning("voice message %s: %s", r.status_code, r.text[:200])
        return False
    except Exception as e:  # noqa: BLE001
        logger.warning("voice message send failed: %s", e)
        return False


async def _speak_to_channel(channel, text: str) -> bool:
    import time
    out = Path(DATA_DIR) / "voice" / f"speak_{int(time.time()*1000)}.ogg"
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = await _tts(text, out)
    if ok:
        # Prefer a real voice message; fall back to a file attachment if the
        # voice-message API rejects it.
        sent = await _send_voice_message(channel, out)
        if not sent:
            try:
                await channel.send(file=discord.File(str(out)))
            except Exception as e:  # noqa: BLE001
                logger.warning("voice send failed: %s", e)
                ok = False
    try:
        out.unlink(missing_ok=True)
    except Exception:
        pass
    return ok
