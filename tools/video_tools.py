"""
video_tools — analyze ANY video link (YouTube, Instagram reels, TikTok…).

`youtube_transcript` only works when a video has captions. This goes
further so Zara can "watch" videos that have no captions (reels, most
TikToks, talking-head clips):

  1. Try captions via yt-dlp (fast, accurate when present).
  2. Else download a small/low-res copy, sample a handful of keyframes
     with ffmpeg, and run each through the local multimodal model
     (gemma vision) to describe what's on screen.
  3. Return the combined material (title + description + transcript or
     frame descriptions) so the gateway LLM can summarise/answer.

yt-dlp handles the platform list; ffmpeg does the frame sampling; the
vision call hits the same Ollama multimodal endpoint as photo vision.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests

from tools.youtube_tools import _transcript, SAVE_DIR, _YT_FAST
from core.config import OLLAMA_URL, MODEL, VISION_MODEL, VISION_FRAMES

logger = logging.getLogger(__name__)

_N_FRAMES = VISION_FRAMES   # frames sampled per clip (configurable; the
                            # better VLM is slower, so this balances depth
                            # vs latency — bumped from 3)
_FRAME_TIMEOUT = 90         # download cap (fail fast rather than hang)
_VISION_TIMEOUT = 120       # the big VLM is cloud-latency slow (~30s/frame)


def _have(bin_: str) -> bool:
    return shutil.which(bin_) is not None


def _metadata(url: str) -> dict:
    """title + description + duration via yt-dlp, best-effort."""
    if not _have("yt-dlp"):
        return {}
    try:
        p = subprocess.run(
            ["yt-dlp", "--dump-single-json", "--no-playlist", url],
            capture_output=True, text=True, timeout=60,
        )
        if p.returncode == 0 and p.stdout.strip():
            d = json.loads(p.stdout)
            return {
                "title": d.get("title", ""),
                "description": (d.get("description") or "")[:600],
                "duration": d.get("duration"),
                "uploader": d.get("uploader", ""),
            }
    except Exception:
        pass
    return {}


def _download_lowres(url: str) -> tuple[Path | None, str | None]:
    """Download a small, low-res copy for frame sampling."""
    if not _have("yt-dlp"):
        return None, "yt-dlp not installed"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="vid_", dir=str(SAVE_DIR)))
    tmpl = str(d / "v.%(ext)s")
    argv = ["yt-dlp", "-o", tmpl,
            "-f", "best[height<=480][ext=mp4]/best[height<=480]/best",
            "--max-filesize", "120M", "--no-playlist", *_YT_FAST, url]
    try:
        subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=_FRAME_TIMEOUT)
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return None, f"download error: {e}"
    files = [f for f in d.glob("*") if f.is_file()]
    if not files:
        shutil.rmtree(d, ignore_errors=True)
        return None, "couldn't download the video for frame analysis"
    return max(files, key=lambda f: f.stat().st_mtime), None


def _duration(path: Path) -> float:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=20,
        )
        return float(p.stdout.strip())
    except Exception:
        return 0.0


def _keyframes(path: Path, n: int = _N_FRAMES) -> list[Path]:
    """Sample n evenly-spaced JPEG frames from the video."""
    dur = _duration(path)
    frames: list[Path] = []
    out_dir = path.parent
    points = ([dur * (i + 0.5) / n for i in range(n)] if dur > 0
              else [0, 1, 2, 3][:n])
    for i, ts in enumerate(points):
        fp = out_dir / f"frame_{i}.jpg"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.1f}", "-i", str(path),
                 "-frames:v", "1", "-vf", "scale=384:-1", str(fp)],
                capture_output=True, timeout=30,
            )
            if fp.exists() and fp.stat().st_size > 500:
                frames.append(fp)
        except Exception:
            pass
    return frames


def _transcribe_audio(video_path: Path) -> str:
    """Extract the video's audio and transcribe it (vosk). Returns '' on
    silence/failure. Note: accuracy is bound by the small vosk model."""
    if not shutil.which("ffmpeg"):
        return ""
    wav = video_path.parent / (video_path.stem + ".speech.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vn",
             "-ar", "16000", "-ac", "1", str(wav)],
            capture_output=True, timeout=60,
        )
        if not wav.exists() or wav.stat().st_size < 2000:
            return ""
        from utils.voice_handler import transcribe_voice
        return (transcribe_voice(wav) or "").strip()
    except Exception as e:
        logger.warning("video: audio transcribe failed: %s", e)
        return ""
    finally:
        try:
            wav.unlink(missing_ok=True)
        except Exception:
            pass


def describe_image(path: Path, prompt: str) -> str:
    """Ask the multimodal model about one image file. Uses the dedicated
    VISION_MODEL (a strong VLM) and falls back to MODEL (gemma) if it errors
    or returns empty — quality first, but never a hard fail. '' on failure."""
    try:
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
    except Exception as e:
        logger.warning("vision: couldn't read image: %s", e)
        return ""
    # try the vision model, then gemma; dedup if they're the same tag
    chain = [m for i, m in enumerate((VISION_MODEL, MODEL))
             if m and m not in (VISION_MODEL, MODEL)[:i]]
    for model in chain:
        try:
            r = requests.post(
                OLLAMA_URL,
                json={"model": model, "stream": False,
                      "messages": [{"role": "user",
                                    "content": prompt, "images": [b64]}]},
                timeout=_VISION_TIMEOUT,
            )
            if r.status_code == 200:
                out = r.json().get("message", {}).get("content", "").strip()
                if out:
                    return out
            else:
                logger.warning("vision: %s -> HTTP %s", model, r.status_code)
        except Exception as e:
            logger.warning("vision: %s failed: %s", model, e)
    return ""


def _describe_frame(path: Path) -> str:
    """Ask the multimodal model what's in one frame — richer than a single
    sentence so the synthesis has detail to work with."""
    return describe_image(
        path,
        "Describe this video frame concisely but specifically: the people "
        "and what they're doing, the setting, any on-screen text or captions, "
        "and notable objects or branding.")


def _analyze(url: str) -> str:
    # 1. Captions first — fast (~20s) and high-signal. This is the common
    #    case for YouTube. (We deliberately DON'T call yt-dlp
    #    --dump-single-json for metadata here: it was slow/flaky and added
    #    ~60s for little value.)
    text, err = _transcript(url)
    if text and not err:
        return ("Transcript (auto-captions) of the video:\n" + text).strip()

    # 2. No captions (reels, most TikToks) → sample frames + vision.
    path, derr = _download_lowres(url)
    if derr:
        return f"[error] this video has no captions and I couldn't download it for frame analysis: {derr}"
    try:
        frames = _keyframes(path)
        if not frames:
            return "[error] no captions, and couldn't sample frames from the video"
        descs = []
        for i, f in enumerate(frames):
            d = _describe_frame(f)
            if d:
                descs.append(f"Frame {i + 1}: {d}")
        if not descs:
            return "[error] couldn't read the video's frames"
        return ("This video has no captions. Here is what's on screen, from "
                f"{len(descs)} frames sampled across it:\n" + "\n".join(descs))
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)


# ── local file analysis (for attached videos / reels sent to the bot) ──────────

def _analyze_local(path: Path) -> str:
    """Analyze a local video FILE (a Telegram attachment) via keyframes +
    vision. No captions available for a raw file, so always frame-based."""
    p = Path(path)
    if not p.exists() or p.stat().st_size < 1000:
        return "[error] the video file is missing or empty"
    frames = _keyframes(p)
    if not frames:
        return "[error] couldn't read frames from the video"
    descs = []
    for i, f in enumerate(frames):
        d = _describe_frame(f)
        if d:
            descs.append(f"Frame {i + 1}: {d}")
        try:
            f.unlink(missing_ok=True)
        except Exception:
            pass
    if not descs:
        return "[error] couldn't make out the video's frames"
    return ("What's on screen, from %d frames sampled across the video:\n%s"
            % (len(descs), "\n".join(descs)))


async def analyze_local_video(path) -> str:
    """Async + concurrent: extract frames, then describe them all at once
    (the vision calls dominate, so running them in parallel cuts the time
    from ~N×6s to ~6s)."""
    p = Path(path)
    if not p.exists() or p.stat().st_size < 1000:
        return "[error] the video file is missing or empty"
    frames = await asyncio.to_thread(_keyframes, p)
    if not frames:
        return "[error] couldn't read frames from the video"
    # Describe each frame AND transcribe the audio — all concurrently, so
    # the audio comes "for free" alongside the (slower) vision calls.
    jobs = [asyncio.to_thread(_describe_frame, f) for f in frames]
    jobs.append(asyncio.to_thread(_transcribe_audio, p))
    results = await asyncio.gather(*jobs)
    descs, audio = results[:-1], (results[-1] or "").strip()
    for f in frames:
        try:
            f.unlink(missing_ok=True)
        except Exception:
            pass
    frame_lines = [f"Frame {i + 1}: {d}" for i, d in enumerate(descs) if d]

    parts = []
    if audio:
        parts.append("Spoken audio (auto-transcribed):\n" + audio)
    if frame_lines:
        parts.append("On screen, from %d sampled frames:\n%s"
                     % (len(frame_lines), "\n".join(frame_lines)))
    if not parts:
        return "[error] couldn't make out the video's frames or audio"
    return "\n\n".join(parts)


# ── gateway skill fn ───────────────────────────────────────────────────────────

async def analyze_video_fn(args, *, ctx):
    url = (args.get("url") or "").strip()
    if not url:
        return "[error] url is required"
    return await asyncio.to_thread(_analyze, url)
