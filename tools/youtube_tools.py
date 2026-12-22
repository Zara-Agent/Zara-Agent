"""
youtube_tools — YouTube download + transcript for the v2 gateway.

The v1 agent had `/ytdl` (yt-dlp via shell=True, no size limits, v1-only).
This re-implements it for the gateway, hardened:
  - argv exec (shell=False) — no shell injection
  - mp4 capped to 720p + a 1.5GB max-filesize (Telegram-friendly), mp3 audio
  - downloads into a unique temp dir, sends the file, cleans up
  - adds youtube_transcript: pulls auto-captions so Zara can summarise a
    video without downloading it

Registered as long-tail gateway skills (youtube_download, youtube_transcript).
"""

from __future__ import annotations

import os
import asyncio
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

SAVE_DIR = Path(os.environ.get("ZARA_DOWNLOAD_DIR",
                    os.path.expanduser("~/zara_downloads")))  # 2026-07-28: was a hardcoded Termux path; /data is unwritable on the Pi

# YouTube heavily throttles the default web client (100s+ just to fetch the
# page). The android/tv clients usually dodge it and are much faster.
# --socket-timeout bounds each network op so we fail fast instead of hanging.
_YT_FAST = ["--extractor-args", "youtube:player_client=android,tv,web",
            "--socket-timeout", "15", "--retries", "2", "--no-warnings"]


def _have_ytdlp() -> bool:
    return shutil.which("yt-dlp") is not None


# ── download ──────────────────────────────────────────────────────────────────

def _download(url: str, fmt: str = "mp4"):
    """Download a single video as mp4 (≤720p, ≤1.5GB) or mp3. Returns
    (Path, None) or (None, error_message)."""
    if not _have_ytdlp():
        return None, "yt-dlp is not installed"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="ytdl_", dir=str(SAVE_DIR)))
    tmpl = str(d / "%(title).80s.%(ext)s")
    if fmt == "mp3":
        argv = ["yt-dlp", "-o", tmpl, "-x", "--audio-format", "mp3",
                "--audio-quality", "5", "--no-playlist",
                "--restrict-filenames", *_YT_FAST, url]
    else:
        argv = ["yt-dlp", "-o", tmpl,
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
                      "best[height<=720][ext=mp4]/best[height<=720]/best",
                "--merge-output-format", "mp4",
                "--max-filesize", "1500M", "--no-playlist",
                "--restrict-filenames", *_YT_FAST, url]
    try:
        p = subprocess.run(argv, shell=False, capture_output=True,
                           text=True, timeout=300)
    except subprocess.TimeoutExpired:
        shutil.rmtree(d, ignore_errors=True)
        return None, "download timed out — video too long? try mp3."
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return None, f"download error: {e}"

    files = [f for f in d.glob("*") if f.is_file()]
    if not files:
        err = (p.stderr or p.stdout or "")[-400:]
        shutil.rmtree(d, ignore_errors=True)
        if "max-filesize" in err.lower() or "larger than" in err.lower():
            return None, ("that video is over the 1.5GB / 720p cap. "
                          "try format mp3, or a shorter clip.")
        return None, f"download failed: {err.strip()[:300] or 'unknown error'}"
    return max(files, key=lambda f: f.stat().st_mtime), None


# ── transcript ────────────────────────────────────────────────────────────────

def _vtt_to_text(vtt: str) -> str:
    lines, last = [], None
    for raw in vtt.splitlines():
        line = raw.strip()
        if (not line or line == "WEBVTT" or "-->" in line
                or line.isdigit() or line.startswith(("Kind:", "Language:"))):
            continue
        line = re.sub(r"<[^>]+>", "", line)           # inline tags
        line = re.sub(r"\[[^\]]*\]", "", line).strip() # [Music] etc
        if line and line != last:
            lines.append(line)
            last = line
    return " ".join(lines).strip()


def _transcript(url: str):
    if not _have_ytdlp():
        return None, "yt-dlp is not installed"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="ytsub_", dir=str(SAVE_DIR)))
    tmpl = str(d / "sub")
    argv = ["yt-dlp", "--skip-download", "--write-auto-subs", "--write-subs",
            "--sub-langs", "en.*,en", "--sub-format", "vtt",
            "-o", tmpl, "--no-playlist", *_YT_FAST, url]
    try:
        subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        shutil.rmtree(d, ignore_errors=True)
        return None, ("captions fetch timed out — YouTube is throttling "
                      "downloads right now. try again in a bit.")
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return None, f"transcript fetch error: {e}"
    vtts = list(d.glob("*.vtt"))
    if not vtts:
        shutil.rmtree(d, ignore_errors=True)
        return None, "no captions/transcript available for this video"
    text = _vtt_to_text(vtts[0].read_text(encoding="utf-8", errors="replace"))
    shutil.rmtree(d, ignore_errors=True)
    if not text:
        return None, "the transcript was empty"
    return text[:9000], None  # cap for the LLM context


# ── gateway skill fns ──────────────────────────────────────────────────────────

async def youtube_download_fn(args, *, ctx):
    url = (args.get("url") or "").strip()
    fmt = (args.get("format") or "mp4").lower()
    if fmt not in ("mp4", "mp3"):
        fmt = "mp4"
    if not url:
        return "[error] url is required"
    path, err = await asyncio.to_thread(_download, url, fmt)
    if err:
        return f"[error] {err}"
    # Send the file to the current chat via the telethon client.
    import core.android_agent as _a
    client = getattr(_a, "telethon_client", None)
    if client is not None and ctx is not None and ctx.chat_id:
        try:
            await client.send_file(
                int(ctx.chat_id), str(path),
                caption=f"{'🎵' if fmt == 'mp3' else '🎬'} {path.name}",
            )
        except Exception as e:
            return f"[error] downloaded but couldn't send: {e}"
        finally:
            try:
                shutil.rmtree(path.parent, ignore_errors=True)
            except Exception:
                pass
        return f"sent {path.name}"
    return f"downloaded {path.name} (no telegram client to send it)"


async def youtube_transcript_fn(args, *, ctx):
    url = (args.get("url") or "").strip()
    if not url:
        return "[error] url is required"
    text, err = await asyncio.to_thread(_transcript, url)
    if err:
        return f"[error] {err}"
    return text
