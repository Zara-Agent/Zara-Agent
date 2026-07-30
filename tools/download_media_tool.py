"""
download_media_tool — General-purpose media downloader for the tool engine.

Downloads videos/audio from any platform yt-dlp supports (YouTube, Instagram,
TikTok, Twitter/X, Reddit, etc.) and optionally sends to Telegram chat.

Registered as: download_media
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

# Directories (match youtube_tools.py pattern)
SAVE_DIR = Path(os.environ.get("ZARA_DOWNLOAD_DIR",
                    os.path.expanduser("~/zara_downloads")))  # 2026-07-28: was a hardcoded Termux path; /data is unwritable on the Pi

# Fast yt-dlp options (android/tv clients to avoid throttling)
_YT_FAST = ["--extractor-args", "youtube:player_client=android,tv,web",
            "--socket-timeout", "15", "--retries", "2", "--no-warnings"]


def _have_ytdlp() -> bool:
    return shutil.which("yt-dlp") is not None


def _download_media(url: str, fmt: str = "mp4", output_dir: Path | None = None) -> tuple[Path | None, str | None]:
    """Download media from URL. Returns (path, error) tuple."""
    if not _have_ytdlp():
        return None, "yt-dlp is not installed"
    
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="media_", dir=str(output_dir or SAVE_DIR)))
    tmpl = str(d / "%(title).80s.%(ext)s")
    
    if fmt == "mp3":
        argv = ["yt-dlp", "-o", tmpl, "-x", "--audio-format", "mp3",
                "--audio-quality", "5", "--no-playlist",
                "--restrict-filenames", *_YT_FAST, url]
    elif fmt == "mp4":
        argv = ["yt-dlp", "-o", tmpl,
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
                      "best[height<=720][ext=mp4]/best[height<=720]/best",
                "--merge-output-format", "mp4",
                "--max-filesize", "1500M", "--no-playlist",
                "--restrict-filenames", *_YT_FAST, url]
    else:
        # Best quality for unknown formats
        argv = ["yt-dlp", "-o", tmpl, "--no-playlist",
                "--restrict-filenames", *_YT_FAST, url]
    
    try:
        p = subprocess.run(argv, shell=False, capture_output=True,
                           text=True, timeout=300)
    except subprocess.TimeoutExpired:
        shutil.rmtree(d, ignore_errors=True)
        return None, "download timed out — media too large or slow connection"
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return None, f"download error: {e}"
    
    files = [f for f in d.glob("*") if f.is_file()]
    if not files:
        err = (p.stderr or p.stdout or "")[-400:]
        shutil.rmtree(d, ignore_errors=True)
        if "max-filesize" in err.lower():
            return None, "file exceeds 1.5GB size limit — try audio-only (mp3)"
        return None, f"download failed: {err.strip()[:300] or 'unknown error'}"
    
    return max(files, key=lambda f: f.stat().st_mtime), None


# ═════════════════════════════════════════════════════════════════════════════
# Tool Engine Interface
# ═════════════════════════════════════════════════════════════════════════════

async def download_media_fn(client, params):
    """
    Download media (video/audio) from any supported URL.
    
    params:
      url      (str)  — Media URL (YouTube, Instagram, TikTok, Twitter, etc.)
      format   (str)  — "mp4" or "mp3" (default: mp4)
      send     (bool) — Send to Telegram chat (default: False, returns path)
      chat_id  (int)  — Required if send=True
    
    Returns:
      {"status": "ok", "path": "/path/to/file", "sent": bool}
      or
      {"status": "error", "message": "..."}
    """
    url = (params.get("url") or "").strip()
    fmt = (params.get("format") or "mp4").lower()
    should_send = params.get("send", False)
    chat_id = params.get("chat_id")
    
    if not url:
        return {"status": "error", "message": "url is required"}
    
    if fmt not in ("mp4", "mp3"):
        fmt = "mp4"
    
    if should_send and not chat_id:
        return {"status": "error", "message": "chat_id required when send=True"}
    
    path, err = _download_media(url, fmt)
    if err:
        return {"status": "error", "message": err}
    
    result = {
        "status": "ok",
        "path": str(path),
        "filename": path.name,
        "format": fmt,
        "sent": False
    }
    
    if should_send and client and chat_id:
        try:
            await client.send_file(
                int(chat_id), str(path),
                caption=f"{'🎵' if fmt == 'mp3' else '🎬'} {path.name}"
            )
            result["sent"] = True
            # Clean up after sending
            try:
                shutil.rmtree(path.parent, ignore_errors=True)
            except Exception:
                pass
        except Exception as e:
            result["send_error"] = str(e)
    
    return result


# ═════════════════════════════════════════════════════════════════════════════
# Tool Engine Registration Helper
# ═════════════════════════════════════════════════════════════════════════════

def register_download_media(registry: dict):
    """Register download_media with a tool_engine registry."""
    registry["download_media"] = {
        "fn": download_media_fn,
        "description": (
            "download_media: Download video/audio from any platform (YouTube, Instagram, TikTok, etc.)\n"
            "params: url (str), format? ('mp4'|'mp3'), send? (bool), chat_id? (int)\n"
            "Returns: {status, path, filename, sent}"
        ),
    }
    return registry


# ═════════════════════════════════════════════════════════════════════════════
# Standalone CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import asyncio
    
    parser = argparse.ArgumentParser(description="Download media from URL")
    parser.add_argument("url", help="Media URL")
    parser.add_argument("-f", "--format", choices=["mp4", "mp3"], default="mp4")
    parser.add_argument("-o", "--output", help="Output directory")
    args = parser.parse_args()
    
    output_dir = Path(args.output) if args.output else None
    path, err = _download_media(args.url, args.format, output_dir)
    
    if err:
        print(f"Error: {err}", file=__import__('sys').stderr)
        exit(1)
    print(path)
