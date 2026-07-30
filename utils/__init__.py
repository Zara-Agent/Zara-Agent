"""
utils.py — Shared helpers used across modules:
    strip_actions   — remove *action* roleplay markers
    send_email      — Gmail SMTP
    TimerManager    — countdown timers with Termux notifications
    VoiceHandler    — STT (Vosk / termux-speech-to-text) + TTS
"""
import asyncio
import logging
import os
import re
import shlex
import smtplib
import ssl
import subprocess
import threading
import time
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict

from core.config import (
    GMAIL_USER, GMAIL_PASSWORD, SUMMARY_TO_EMAIL,
    TELEGRAM_TOKEN, VOICE_DIR, VOSK_MODEL_PATH,
)

logger = logging.getLogger(__name__)

active_timers: Dict[int, threading.Thread] = {}


# ── Text helpers ──────────────────────────────────────────────────────────────
def strip_actions(text: str) -> str:
    """Remove *action* roleplay markers the LLM sometimes emits."""
    text    = re.sub(r"\*[^*\n]+\*", "", text)
    lines   = [line.strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


# ── Email ─────────────────────────────────────────────────────────────────────
def send_email(subject: str, body: str) -> bool:
    """Send plain-text email via Gmail SMTP."""
    try:
        msg           = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]   = GMAIL_USER
        msg["To"]     = SUMMARY_TO_EMAIL
        msg.attach(MIMEText(body, "plain"))
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx) as s:
            s.login(GMAIL_USER, GMAIL_PASSWORD)
            s.sendmail(GMAIL_USER, SUMMARY_TO_EMAIL, msg.as_string())
        logger.info(f"Email sent to {SUMMARY_TO_EMAIL}")
        return True
    except Exception as e:
        logger.error(f"Email error: {e}")
        return False


# ── Timer ─────────────────────────────────────────────────────────────────────
class TimerManager:
    @staticmethod
    def set_timer(minutes: int, message: str, chat_id: int, bot_token: str):
        def timer_thread():
            time.sleep(minutes * 60)
            try:
                subprocess.run([
                    "termux-notification",
                    "--title", "⏰ Timer Done",
                    "--content", message or "Timer finished!",
                    "--priority", "high", "--sound",
                ], timeout=10)
            except Exception:
                pass
            try:
                if bot_token and chat_id:
                    msg = f"⏰ **Timer Alert!**\\n\\n{message or 'Time is up!'}"
                    subprocess.run([
                        "curl", "-s", "-X", "POST",
                        f"https://api.telegram.org/bot{bot_token}/sendMessage",
                        "-d", f"chat_id={chat_id}",
                        "-d", f"text={msg}",
                        "-d", "parse_mode=Markdown",
                    ], timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
            if chat_id in active_timers:
                del active_timers[chat_id]

        thread = threading.Thread(target=timer_thread, daemon=True)
        active_timers[chat_id] = thread
        thread.start()


# ── Voice ─────────────────────────────────────────────────────────────────────
class VoiceHandler:
    """
    STT: tries Vosk (offline) → termux-speech-to-text → gives up
    TTS: termux-tts-speak → espeak → silent
    Audio conversion: ffmpeg / avconv ogg→wav
    """
    _vosk_model = None
    _vosk_lock  = threading.Lock()

    @classmethod
    def _load_vosk(cls):
        if cls._vosk_model is not None:
            return cls._vosk_model
        with cls._vosk_lock:
            if cls._vosk_model is not None:
                return cls._vosk_model
            try:
                from vosk import Model
                model_path = str(VOSK_MODEL_PATH)
                if not Path(model_path).exists():
                    logger.warning(f"Vosk model not found at {model_path}.")
                    return None
                cls._vosk_model = Model(model_path)
                logger.info("Vosk model loaded")
                return cls._vosk_model
            except ImportError:
                logger.warning("vosk not installed: pip install vosk")
                return None
            except Exception as e:
                logger.error(f"Vosk load error: {e}")
                return None

    @staticmethod
    def _ogg_to_wav(ogg_path: Path, wav_path: Path) -> bool:
        for cmd in [
            f"ffmpeg -y -i {shlex.quote(str(ogg_path))} -ar 16000 -ac 1 -f wav {shlex.quote(str(wav_path))}",
            f"avconv -y -i {shlex.quote(str(ogg_path))} -ar 16000 -ac 1 -f wav {shlex.quote(str(wav_path))}",
        ]:
            try:
                r = subprocess.run(cmd, shell=True, timeout=30, capture_output=True)
                if wav_path.exists() and wav_path.stat().st_size > 100:
                    return True
            except Exception:
                pass
        return False

    @classmethod
    def transcribe(cls, audio_path: Path) -> str:
        wav_path  = audio_path.with_suffix(".wav")
        converted = cls._ogg_to_wav(audio_path, wav_path)
        if not converted:
            wav_path = audio_path

        # Strategy 1: Vosk (offline)
        try:
            import json as _json
            import wave
            from vosk import KaldiRecognizer
            model = cls._load_vosk()
            if model:
                wf      = wave.open(str(wav_path), "rb")
                rec     = KaldiRecognizer(model, wf.getframerate())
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
                    return text
        except Exception as e:
            logger.debug(f"Vosk transcribe error: {e}")

        # Strategy 2: termux-speech-to-text
        try:
            import json as _json
            r = subprocess.run(
                "termux-speech-to-text",
                shell=True, capture_output=True, text=True, timeout=15
            )
            if r.returncode == 0 and r.stdout.strip():
                data = _json.loads(r.stdout)
                text = data.get("transcript", "")
                if text:
                    return text
        except Exception:
            pass

        return ""

    @staticmethod
    def speak(text: str) -> bool:
        clean = re.sub(r"[*_`#\[\]()]", "", text)[:400]
        try:
            subprocess.Popen(
                ["termux-tts-speak", clean],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return False
        except Exception:
            pass
        try:
            subprocess.Popen(
                ["espeak", "-v", "en-gb+f4", "-s", "130", "-p", "72", clean],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return False
        except Exception:
            pass
        return False

    @staticmethod
    def _detect_voice(text: str) -> str:
        import re
        # Check if the text contains Devanagari characters (Hindi script)
        if re.search(r"[\u0900-\u097F]", text):
            return "hi-IN-SwaraNeural"
        
        # High-precision Hinglish keyword detection (avoiding common English pronouns/helpers)
        hinglish_words = {
            "kya", "bhai", "yaar", "haan", "nhi", "nahi", "achha", "accha",
            "tum", "mera", "meri", "apna", "apni", "hoga", "hogi", "kar",
            "raha", "rahi", "rha", "rhi", "kuch", "aisa", "toh",
            "hoon", "tha", "thi", "mujhe", "tujhe", "aapko", "chahiye", "chalo",
            "karo", "karna", "krna", "rhei", "rhe", "kise", "kaha", "kahan",
            "kaise", "kyu", "kyon", "kyun", "sabse", "saath", "liye", "baat",
            "bolna", "samajh", "samjhe", "samjha", "likhna", "dena", "lena", "jana"
        }
        
        # Tokenize and match
        words = set(re.findall(r"\b[a-zA-Z']+\b", text.lower()))
        if words.intersection(hinglish_words):
            return "hi-IN-SwaraNeural"
            
        # Get active mode from zara_mode.json
        mode = "friday"
        try:
            import json
            from core.config import DATA_DIR
            from pathlib import Path
            mode_file = Path(DATA_DIR) / "zara_mode.json"
            if mode_file.exists():
                mode = json.loads(mode_file.read_text()).get("mode", "friday")
        except Exception:
            pass

        # Try to load the user-configured voice
        try:
            import json
            from core.config import DATA_DIR
            from pathlib import Path
            voice_state_file = Path(DATA_DIR) / "zara_voice.json"
            if voice_state_file.exists():
                state = json.loads(voice_state_file.read_text())
                if "voice" in state:
                    return state["voice"]
        except Exception:
            pass
            
        if mode == "casual":
            return "en-US-AvaNeural"
        return "en-IE-EmilyNeural"

    @staticmethod
    async def send_voice_reply(event, text: str) -> bool:
        try:
            import edge_tts
            # Push dynamic "recording voice note..." status in Telegram chat header during voice generation and transcoding
            async with event.client.action(event.chat_id, 'record-audio'):
                VOICE_DIR.mkdir(parents=True, exist_ok=True)
                ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
                mp3_path = VOICE_DIR / f"reply_{ts}.mp3"
                ogg_path = VOICE_DIR / f"reply_{ts}.ogg"
                
                # Extract and parse dynamic tone tag if present
                tone = "normal"
                import re
                m = re.match(r"^\[TONE:\s*([a-zA-Z]+)\]", text, re.IGNORECASE)
                if m:
                    tone = m.group(1).lower()
                    clean_text = text[m.end():].strip()
                else:
                    clean_text = text.strip()
                    
                clean = re.sub(r"[*_`#\[\]()]", "", clean_text)[:600]
                # Strip all emojis (including BMP and supplemental planes) to prevent reading them aloud
                clean = re.sub(r"[\U00010000-\U0010ffff]", "", clean)
                clean = re.sub(r"[\u2600-\u27BF\u2300-\u23FF\u2B50\u2190-\u21FF]", "", clean)
                
                # Map tones to slightly slower speeds and lower pitches to be highly soothing and natural
                tone_mappings = {
                    "calm": {"rate": "-16%", "pitch": "-6Hz"},
                    "excited": {"rate": "-6%", "pitch": "-2Hz"},
                    "happy": {"rate": "-8%", "pitch": "-3Hz"},
                    "soft": {"rate": "-18%", "pitch": "-7Hz"},
                    "gentle": {"rate": "-18%", "pitch": "-7Hz"},
                    "serious": {"rate": "-12%", "pitch": "-5Hz"},
                    "thoughtful": {"rate": "-16%", "pitch": "-6Hz"},
                    "normal": {"rate": "-12%", "pitch": "-4Hz"}
                }
                
                style = tone_mappings.get(tone, tone_mappings["normal"])
                rate = style["rate"]
                pitch = style["pitch"]
                
                # Generate premium, ultra-realistic human female neural voice!
                voice = VoiceHandler._detect_voice(clean)
                
                # Use optimized percentage-based pitch shifts for the default Friday voice
                if voice == "en-IE-EmilyNeural":
                    friday_mappings = {
                        "calm": {"rate": "-16%", "pitch": "-6Hz"},
                        "excited": {"rate": "-6%", "pitch": "-2Hz"},
                        "happy": {"rate": "-8%", "pitch": "-3Hz"},
                        "soft": {"rate": "-18%", "pitch": "-7Hz"},
                        "gentle": {"rate": "-18%", "pitch": "-7Hz"},
                        "serious": {"rate": "-12%", "pitch": "-5Hz"},
                        "thoughtful": {"rate": "-16%", "pitch": "-6Hz"},
                        "normal": {"rate": "-12%", "pitch": "-4Hz"}
                    }
                    f_style = friday_mappings.get(tone, friday_mappings["normal"])
                    rate = f_style["rate"]
                    pitch = f_style["pitch"]

                try:
                    communicate = edge_tts.Communicate(clean, voice, rate=rate, pitch=pitch)
                    await communicate.save(str(mp3_path))
                except Exception as e:
                    logger.warning(f"Primary voice {voice} failed: {e}. Attempting premium British female fallback (Sonia)...")
                    # Fall back to Sonia (British Female) or Ava (Expressive US Female) if Emily is down to preserve female identity
                    fallback_voice = "en-GB-SoniaNeural" if voice == "en-IE-EmilyNeural" else "en-US-AvaNeural"
                    try:
                        communicate = edge_tts.Communicate(clean, fallback_voice, rate=rate, pitch=pitch)
                        await communicate.save(str(mp3_path))
                    except Exception as e2:
                        logger.error(f"Fallback voice {fallback_voice} failed: {e2}. Forcing standard Aria voice...")
                        try:
                            communicate = edge_tts.Communicate(clean, "en-US-AriaNeural")
                            await communicate.save(str(mp3_path))
                        except Exception as e3:
                            logger.critical(f"All Edge-TTS voices completely failed: {e3}")
                            raise e3
                
                if mp3_path.exists() and mp3_path.stat().st_size > 200:
                    # Transcode to native ogg with opus codec at high-fidelity bitrate to completely eliminate compression noise
                    # Apply professional lowpass and treble audio filters to make it sound warm, soft, and velvety without booming low-mid vowel resonance
                    t_res = subprocess.run(
                        f"ffmpeg -y -i {shlex.quote(str(mp3_path))} -af \"lowpass=f=7500,treble=g=-7\" -c:a libopus -b:a 64k -vbr on -compression_level 10 {shlex.quote(str(ogg_path))}",
                        shell=True, timeout=15, capture_output=True
                    )
                    if ogg_path.exists() and ogg_path.stat().st_size > 200:
                        await event.client.send_file(event.chat_id, ogg_path, voice_note=True, reply_to=event.message.id)
                        ogg_path.unlink(missing_ok=True)
                    else:
                        await event.client.send_file(event.chat_id, mp3_path, voice_note=True, reply_to=event.message.id)
                    mp3_path.unlink(missing_ok=True)
                    return True
        except Exception as e:
            logger.error(f"Voice reply error: {e}", exc_info=True)
        return False


def _extract_pdf_via_opendataloader(pdf_path: str, max_chars: int) -> str:
    """Structured Markdown via opendataloader-pdf. Returns "" if unavailable.

    2026-07-28. Needs the portable JRE at /mnt/java (the root SD card is 87%
    full, so Java lives on the 1TB drive). Any failure returns "" so the
    caller falls back to pypdf.
    """
    import glob as _glob
    import os as _os
    import shutil as _shutil
    import tempfile as _tempfile
    try:
        import opendataloader_pdf
    except Exception:
        return ""
    if not _os.environ.get("JAVA_HOME") and not _shutil.which("java"):
        return ""
    out_dir = _tempfile.mkdtemp(prefix="odlpdf_")
    try:
        opendataloader_pdf.convert(
            input_path=pdf_path, output_dir=out_dir,
            format="markdown", quiet=True)
        parts = []
        for f in sorted(_glob.glob(_os.path.join(out_dir, "**", "*.md"),
                                   recursive=True)):
            with open(f, encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read())
        text = "\n".join(parts).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[PDF Content Truncated due to size limit]"
        return text
    except Exception as e:
        logger.warning(f"opendataloader-pdf failed, falling back to pypdf: {e}")
        return ""
    finally:
        _shutil.rmtree(out_dir, ignore_errors=True)


def extract_pdf_text(pdf_path: str, max_chars: int = 50000) -> str:
    # Prefer structured Markdown (headings/tables); fall back to flat pypdf.
    structured = _extract_pdf_via_opendataloader(pdf_path, max_chars)
    if structured:
        return structured
    try:
        import pypdf
        reader = pypdf.PdfReader(pdf_path)
        text_parts = []
        current_len = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if current_len + len(page_text) > max_chars:
                text_parts.append(page_text[:max_chars - current_len])
                text_parts.append("\n\n[PDF Content Truncated due to size limit]")
                break
            text_parts.append(page_text)
            current_len += len(page_text)
        return "\n".join(text_parts).strip()
    except Exception as e:
        logger.error(f"Error extracting PDF: {e}")
        return f"Error extracting PDF: {e}"


def ocr_image_file(file_path: str) -> str:
    """
    Extracts text from an image file using the OCR.space Free API.
    """
    try:
        import os
        import requests
        
        api_key = os.environ.get("OCR_API_KEY", "helloworld")
        url = "https://api.ocr.space/parse/image"
        
        if not os.path.exists(file_path):
            return f"Error: Image file not found at {file_path}"
            
        with open(file_path, "rb") as f:
            payload = {
                "apikey": api_key,
                "language": "eng",
                "isOverlayRequired": "false"
            }
            files = {
                "file": f
            }
            logger.info(f"Sending OCR request to OCR.space for {file_path}...")
            r = requests.post(url, data=payload, files=files, timeout=20)
            
        if r.status_code != 200:
            return f"Error: OCR.space API returned HTTP status {r.status_code}"
            
        res = r.json()
        if res.get("IsErroredOnProcessing"):
            err = res.get("ErrorMessage") or "Unknown processing error"
            return f"Error: OCR processing failed: {err}"
            
        results = res.get("ParsedResults")
        if not results:
            return "Error: No OCR results returned."
            
        parsed_text = results[0].get("ParsedText") or ""
        return parsed_text.strip()
        
    except Exception as e:
        logger.error(f"OCR failed for {file_path}: {e}")
        return f"Error: OCR failed: {e}"


def log_ollama_downtime(event_type: str, details: str):
    """
    Logs raw Telegram messages and webhook events to a dedicated recovery log file
    only when the Ollama LLM service goes down.
    """
    try:
        from core.config import DATA_DIR
        log_dir = Path(DATA_DIR)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "ollama_downtime.log"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{ts}] [{event_type}] {details}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
        logger.info(f"Ollama downtime logged: {event_type}")
    except Exception as e:
        logger.error(f"Failed to log Ollama downtime: {e}")

# Ensure the recovery downtime log file always exists on import
try:
    from core.config import DATA_DIR
    _log_dir = Path(DATA_DIR)
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_path = _log_dir / "ollama_downtime.log"
    if not _log_path.exists():
        _log_path.touch()
except Exception as _e:
    logger.warning(f"Could not initialize ollama_downtime.log: {_e}")

