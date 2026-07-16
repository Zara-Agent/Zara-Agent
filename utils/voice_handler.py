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


# Vosk models are expensive to load from disk — cache the loaded Model
# objects by path so a per-note dual-language transcribe doesn't reload them.
_MODEL_CACHE: dict = {}


def _load_model(model_path: str):
    if not model_path or not Path(model_path).exists():
        return None
    m = _MODEL_CACHE.get(model_path)
    if m is None:
        try:
            from vosk import Model
            m = Model(model_path)
            _MODEL_CACHE[model_path] = m
        except Exception as e:  # noqa: BLE001
            logger.warning("voice: failed to load vosk model %s: %s", model_path, e)
            return None
    return m


def _recognize(wav_path: Path, model_path: str) -> tuple[str, float]:
    """Transcribe with one model. Returns (text, avg_word_confidence).
    Confidence lets us pick the right language model when several are tried —
    the matching model scores its words far higher than a mismatched one."""
    model = _load_model(model_path)
    if model is None:
        return "", 0.0
    try:
        import json as _json
        import wave
        from vosk import KaldiRecognizer

        wf = wave.open(str(wav_path), "rb")
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)  # need per-word conf for language picking
        texts: list[str] = []
        confs: list[float] = []

        def _absorb(obj: dict) -> None:
            if obj.get("text"):
                texts.append(obj["text"])
            for w in obj.get("result", []) or []:
                if "conf" in w:
                    confs.append(float(w["conf"]))

        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                _absorb(_json.loads(rec.Result()))
        _absorb(_json.loads(rec.FinalResult()))
        wf.close()
        text = " ".join(t for t in texts if t).strip()
        avg = (sum(confs) / len(confs)) if confs else 0.0
        return text, avg
    except Exception as e:  # noqa: BLE001
        logger.warning("voice: recognize failed (%s): %s", model_path, e)
        return "", 0.0


def transcribe_voice(voice_path: Path, lang: str = "auto") -> str:
    """Transcribe a voice note (OGG or WAV) using Vosk.

    ``lang``:
      - "en" → English model only
      - "hi" → Hindi model only (falls back to English if HI not installed)
      - "auto" (default) → try both and keep the higher-confidence transcript.
        NOTE: auto is UNRELIABLE across languages — the English model maps
        Hindi audio to confident-but-wrong English words and can win. For
        dependable Hindi, set the chat to "hi" (set_stt_language skill).
    Returns the transcribed text, or an empty string on failure.
    """
    wav_path = voice_path.with_suffix(".wav")
    if voice_path.suffix.lower() != ".wav":
        if not _ogg_to_wav(voice_path, wav_path):
            logger.warning("voice: failed to convert %s to wav", voice_path)
            wav_path = voice_path  # try the original anyway

    from core.config import VOSK_MODEL_PATH_HI
    en = str(VOSK_MODEL_PATH)
    hi = str(VOSK_MODEL_PATH_HI) if (VOSK_MODEL_PATH_HI
                                     and Path(VOSK_MODEL_PATH_HI).exists()) else None

    # HYBRID (best for Hinglish, e.g. "a chat message"): run BOTH models but
    # PREFER the Hindi transcript. The English model maps Hindi audio to
    # confident-but-wrong English words (which is why plain "auto" fails on
    # Hindi); the Hindi model transcribes mixed speech far more faithfully and
    # English loanwords still come through phonetically. Fall back to English
    # only when Hindi yields basically nothing.
    if lang == "hybrid":
        if not hi:
            candidates = [("en", en)]
        else:
            text_hi, conf_hi = _recognize(wav_path, hi)
            text_en, conf_en = _recognize(wav_path, en)
            logger.info("voice: [hybrid] hi(conf=%.2f)=%r | en(conf=%.2f)=%r",
                        conf_hi, text_hi[:60], conf_en, text_en[:60])
            hw, ew = len(text_hi.split()), len(text_en.split())
            if hw >= 1 and (conf_hi >= 0.45 or hw >= ew):
                return text_hi
            return text_en or text_hi
    elif lang == "en":
        candidates = [("en", en)]
    elif lang == "hi":
        candidates = [("hi", hi or en)]
    else:  # auto
        candidates = [("en", en)] + ([("hi", hi)] if hi else [])

    best_text, best_score, best_lang = "", -1.0, ""
    for tag, mp in candidates:
        text, conf = _recognize(wav_path, mp)
        # diagnostic: log EVERY candidate so language-pick issues are visible
        logger.info("voice: [%s] conf=%.2f text=%r", tag, conf, text[:60])
        if not text:
            continue
        # rank by confidence, tie-break on word count (longer real transcript)
        score = conf + min(len(text.split()), 50) * 0.001
        if score > best_score:
            best_text, best_score, best_lang = text, score, tag
    if best_text:
        logger.info("voice: transcribed %d chars from %s (lang=%s, picked=%s)",
                    len(best_text), voice_path.name, lang, best_lang)
    return best_text


# ── TTS (text-to-speech) ────────────────────────────────────────────────────

def _clean_for_speech(text: str, max_chars: int = 700) -> str:
    """Turn chat/markdown text into something that sounds natural read
    aloud: drop markdown, code, URLs and emoji; trim to a sentence."""
    t = text
    # code blocks / inline code → dropped (reading code aloud is useless)
    t = re.sub(r"```.*?```", " ", t, flags=re.DOTALL)
    t = re.sub(r"`[^`]*`", " ", t)
    # URLs → the word "link" (don't spell out the whole URL)
    t = re.sub(r"https?://\S+", "link", t)
    # markdown emphasis / headers / bullets / blockquotes
    t = re.sub(r"[*_#>]+", " ", t)
    t = re.sub(r"^\s*[-•]\s*", " ", t, flags=re.MULTILINE)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)  # [text](url) → text
    # emoji + symbol ranges
    t = re.sub(r"[\U00010000-\U0010ffff]", "", t)
    t = re.sub(r"[←-➿⬀-⯿⌀-⏿]", "", t)
    # collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        # cut at the last sentence end before the cap, so it doesn't
        # stop mid-word
        cut = t[:max_chars]
        m = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        t = (cut[: m + 1] if m > 80 else cut).strip()
    return t


async def synthesize_voice(text: str, out_path: Path, max_chars: int = 700) -> bool:
    """Synthesize text to an OGG voice note using edge-tts.

    ``max_chars`` caps how much is read aloud — the default 700 suits a
    short chat reply; the on-demand ``speak`` skill passes a much larger
    value so a full transcript is voiced rather than truncated.

    Returns True if ``out_path`` was written successfully.
    """
    clean = _clean_for_speech(text, max_chars=max_chars)
    if not clean.strip():
        logger.warning("voice: nothing to synthesize after cleaning")
        return False

    from core.config import VOICE_NAME, VOICE_NAME_EN, VOICE_RATE, VOICE_PITCH
    # Voice follows the active persona mode: the English personas
    # (friday / jarvis / hermes) speak in the English voice; everything
    # else (casual, etc.) uses the Hindi voice so Hinglish sounds natural.
    try:
        import json as _json
        from core.config import DATA_DIR as _DD
        _mode = _json.loads((Path(_DD) / "zara_mode.json").read_text()).get("mode", "casual")
    except Exception:
        _mode = "casual"
    _voice = VOICE_NAME_EN if _mode in ("friday", "jarvis", "hermes") else VOICE_NAME
    mp3_tmp = out_path.with_suffix(".mp3")
    try:
        import edge_tts
        communicate = edge_tts.Communicate(
            clean, _voice, rate=VOICE_RATE, pitch=VOICE_PITCH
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
