"""voice_handler.py — gateway voice note pipeline.

Handles incoming Telegram voice notes (OGG/Opus → WAV → Vosk STT) and
optional voice replies (text → edge-tts/gTTS → OGG/Opus voice note).

This module is intentionally separate from utils.py's VoiceHandler so the
gateway path can depend on it without pulling in the legacy v1 code.

Dependencies (Termux):
    pip install vosk gtts edge-tts
    pkg install ffmpeg

The Vosk model must be downloaded separately:
    wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
    unzip -d ~/vosk-model
"""
from __future__ import annotations

import logging
import re
import shlex
import subprocess
from pathlib import Path
from typing import Optional

from core.config import VOICE_DIR, VOSK_MODEL_PATH, VOICE_REPLY


logger = logging.getLogger(__name__)


# ── STT (speech-to-text) ────────────────────────────────────────────────────

def _ogg_to_wav(ogg_path: Path, wav_path: Path) -> bool:
    """Convert OGG/Opus to mono 16kHz WAV for Vosk."""
    cmd = [
        "ffmpeg", "-y", "-i", str(ogg_path),
        "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path),
    ]
    try:
        subprocess.run(cmd, shell=False, timeout=30, capture_output=True)
        return wav_path.exists() and wav_path.stat().st_size > 100
    except Exception:
        return False


def transcribe_voice(voice_path: Path) -> str:
    """Transcribe a voice note (OGG or WAV) using Vosk.

    Returns the transcribed text, or an empty string on failure.
    """
    wav_path = voice_path.with_suffix(".wav")
    if voice_path.suffix.lower() != ".wav":
        if not _ogg_to_wav(voice_path, wav_path):
            logger.warning("voice: failed to convert %s to wav", voice_path)
            wav_path = voice_path  # try the original anyway

    try:
        import json as _json
        import wave
        from vosk import Model, KaldiRecognizer

        model_path = str(VOSK_MODEL_PATH)
        if not Path(model_path).exists():
            logger.warning("voice: vosk model not found at %s", model_path)
            return ""

        model = Model(model_path)
        wf = wave.open(str(wav_path), "rb")
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(False)
        results = []
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                results.append(_json.loads(rec.Result()).get("text", ""))
        results.append(_json.loads(rec.FinalResult()).get("text", ""))
        wf.close()
        text = " ".join(r for r in results if r).strip()
        if text:
            logger.info("voice: transcribed %d chars from %s", len(text), voice_path.name)
        return text
    except Exception as e:
        logger.warning("voice: transcribe failed: %s", e)
        return ""


# ── TTS (text-to-speech) ────────────────────────────────────────────────────

async def synthesize_voice(text: str, out_path: Path) -> bool:
    """Synthesize text to an OGG voice note using edge-tts.

    Returns True if ``out_path`` was written successfully.
    """
    clean = re.sub(r"[*_`#\[\]()❌✅✨🎉😊😂🥺👉👈]", "", text)[:600]
    # strip emoji ranges
    clean = re.sub(r"[\U00010000-\U0010ffff]", "", clean)
    clean = re.sub(r"[☀-➿⌀-⏿⭐←-⇿]", "", clean)
    if not clean.strip():
        logger.warning("voice: nothing to synthesize after cleaning")
        return False

    mp3_tmp = out_path.with_suffix(".mp3")
    try:
        import edge_tts
        communicate = edge_tts.Communicate(
            clean, "en-IE-EmilyNeural", rate="-12%", pitch="-4Hz"
        )
        await communicate.save(str(mp3_tmp))
    except Exception as e:
        logger.warning("voice: edge-tts failed: %s", e)
        # fallback to gTTS
        try:
            from gtts import gTTS
            tts = gTTS(clean, lang="en", tld="ie")
            tts.save(str(mp3_tmp))
        except Exception as e2:
            logger.error("voice: gTTS fallback also failed: %s", e2)
            return False

    if not mp3_tmp.exists() or mp3_tmp.stat().st_size < 200:
        return False

    # transcode to ogg/opus
    cmd = [
        "ffmpeg", "-y", "-i", str(mp3_tmp),
        "-c:a", "libopus", "-b:a", "64k", "-vbr", "on",
        "-compression_level", "10", str(out_path),
    ]
    try:
        subprocess.run(cmd, shell=False, timeout=15, capture_output=True)
    except Exception:
        pass

    mp3_tmp.unlink(missing_ok=True)
    return out_path.exists() and out_path.stat().st_size > 200


# ── Telegram helpers ──────────────────────────────────────────────────────────

async def download_voice_note(event) -> Optional[Path]:
    """Download a Telegram voice note to ``VOICE_DIR``.

    Returns the downloaded path, or None on failure.
    """
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    ts = event.date.strftime("%Y%m%d_%H%M%S") if event.date else "unknown"
    path = VOICE_DIR / f"voice_{event.chat_id}_{ts}.ogg"
    try:
        await event.message.download_media(file=str(path))
        if path.exists() and path.stat().st_size > 100:
            return path
    except Exception as e:
        logger.warning("voice: download failed: %s", e)
    return None


async def send_voice_reply(event, text: str) -> bool:
    """Send ``text`` as a voice note reply to the given event."""
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    ts = event.date.strftime("%Y%m%d_%H%M%S") if event.date else "now"
    ogg_path = VOICE_DIR / f"reply_{event.chat_id}_{ts}.ogg"
    ok = await synthesize_voice(text, ogg_path)
    if not ok:
        return False
    try:
        await event.client.send_file(
            event.chat_id, ogg_path, voice_note=True, reply_to=event.message.id
        )
        ogg_path.unlink(missing_ok=True)
        return True
    except Exception as e:
        logger.error("voice: send failed: %s", e)
        return False
