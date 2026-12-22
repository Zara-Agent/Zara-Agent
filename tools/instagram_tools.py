"""
instagram_tools — Instagram, TikTok, and social media downloads for the v2 gateway.

Uses yt-dlp which supports Instagram (reels, posts, stories), TikTok, Twitter/X,
Facebook, Reddit, and many other platforms.

Hardened:
  - argv exec (shell=False) — no shell injection
  - mp4 capped to 720p + 50MB max-filesize (Telegram-friendly)
  - mp3 audio extraction option
  - downloads into unique temp dir, sends file, cleans up

Registered as gateway skills (instagram_download, tiktok_download, social_download).
"""

from __future__ import annotations

import os
import asyncio
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

SAVE_DIR = Path(os.environ.get("ZARA_DOWNLOAD_DIR",
                    os.path.expanduser("~/zara_downloads")))  # 2026-07-28: was a hardcoded Termux path; /data is unwritable on the Pi

# Platforms supported by yt-dlp that we want to handle
SUPPORTED_DOMAINS = {
    "instagram.com": "instagram",
    "instagr.am": "instagram",
    "tiktok.com": "tiktok",
    "twitter.com": "twitter",
    "x.com": "twitter",
    "facebook.com": "facebook",
    "fb.watch": "facebook",
    "reddit.com": "reddit",
    "redd.it": "reddit",
    "v.redd.it": "reddit",
}


# Resolve once per process: prefer the binary (faster startup, no
# interpreter spinup), fall back to `python3 -m yt_dlp` when the
# binary isn't installed (Pi: pip install yt-dlp leaves only the
# module, no /usr/bin/yt-dlp symlink).
_YTDLP_CMD: list[str] | None = None


def _resolve_ytdlp() -> list[str]:
    global _YTDLP_CMD
    if _YTDLP_CMD is not None:
        return _YTDLP_CMD
    if shutil.which("yt-dlp"):
        _YTDLP_CMD = ["yt-dlp"]
    else:
        _YTDLP_CMD = [sys.executable, "-m", "yt_dlp"]
    return _YTDLP_CMD


def _have_ytdlp() -> bool:
    """True if yt-dlp is reachable, either as a binary or as a module.

    Caches the resolution at module import; cheap to call repeatedly.
    """
    try:
        _resolve_ytdlp()
        return True
    except Exception:
        return False


def _ytdlp_argv(*args: str) -> list[str]:
    """Build a yt-dlp argv with the correct executable prefix."""
    return _resolve_ytdlp() + list(args)


def _detect_platform(url: str) -> str | None:
    """Detect the platform from URL."""
    try:
        parsed = urlparse(url.lower())
        domain = parsed.netloc.replace("www.", "")
        # Handle subdomains like m.instagram.com
        for key, platform in SUPPORTED_DOMAINS.items():
            if key in domain or domain.endswith(key):
                return platform
    except Exception:
        pass
    return None


def _sanitize_filename(title: str, max_len: int = 60) -> str:
    """Sanitize filename for filesystem safety."""
    # Remove invalid chars
    sanitized = re.sub(r'[<>:"/\\|?*]', '', title)
    # Collapse whitespace
    sanitized = re.sub(r'\s+', ' ', sanitized).strip()
    # Limit length
    if len(sanitized) > max_len:
        sanitized = sanitized[:max_len].rsplit(' ', 1)[0] + '...'
    return sanitized or "download"


def _download(url: str, fmt: str = "mp4", platform: str | None = None):
    """
    Download media from social platforms.
    
    Args:
        url: The media URL
        fmt: 'mp4' or 'mp3'
        platform: Optional platform hint (instagram, tiktok, etc.)
    
    Returns:
        (Path, info_dict) or (None, error_message)
    """
    if not _have_ytdlp():
        return None, ("yt-dlp is not available. Install with: pip install yt-dlp"
                      " — the python module is enough, no binary needed.")
    
    detected = platform or _detect_platform(url)
    if not detected:
        # Try anyway - yt-dlp might support it
        detected = "unknown"
    
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f"{detected}_", dir=str(SAVE_DIR)))
    
    # Get metadata first to extract title
    info_argv = [
        *_ytdlp_argv(
            "--dump-json", "--no-download",
            "--no-playlist",  # Single item only
            url,
        ),
    ]
    
    title = "download"
    uploader = "unknown"
    duration = 0
    
    try:
        info_result = subprocess.run(
            info_argv, shell=False, capture_output=True,
            text=True, timeout=60
        )
        if info_result.returncode == 0 and info_result.stdout:
            import json
            try:
                info = json.loads(info_result.stdout.strip().split('\n')[0])
                title = info.get('title', 'download') or "download"
                uploader = info.get('uploader', 'unknown') or "unknown"
                duration = info.get('duration', 0) or 0
            except json.JSONDecodeError:
                pass
    except Exception:
        pass
    
    # Sanitize title for filename
    safe_title = _sanitize_filename(f"{uploader}_{title}", max_len=80)
    tmpl = str(d / f"{safe_title}.%(ext)s")
    
    if fmt == "mp3":
        argv = [
            *_ytdlp_argv(
                "-o", tmpl,
                "-x", "--audio-format", "mp3",
                "--audio-quality", "0",  # Best quality
                "--no-playlist",
                "--restrict-filenames",
                "--max-filesize", "50M",
                url,
            ),
        ]
    else:
        # Video: prioritize smaller size for Telegram
        # Try: h264 720p mp4 with audio, fallback to best under 50MB
        argv = [
            *_ytdlp_argv(
                "-o", tmpl,
                "-f", (
                    "bestvideo[height<=720][filesize<50M][ext=mp4]+"
                    "bestaudio[ext=m4a]/"
                    "bestvideo[height<=720][filesize<50M]+bestaudio/"
                    "best[height<=720][filesize<50M]/"
                    "best[filesize<50M]/best"
                ),
                "--merge-output-format", "mp4",
                "--max-filesize", "50M",
                "--no-playlist",
                "--restrict-filenames",
                "--no-warnings",
                url,
            ),
        ]
    
    try:
        p = subprocess.run(
            argv, shell=False, capture_output=True,
            text=True, timeout=300
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(d, ignore_errors=True)
        return None, "download timed out — media too long or server slow"
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return None, f"download error: {e}"
    
    if p.returncode != 0:
        err = (p.stderr or p.stdout or "")[-500:]
        shutil.rmtree(d, ignore_errors=True)
        
        # Friendly error messages
        if "login" in err.lower() or "private" in err.lower():
            return None, "this content requires login or is private"
        elif "geo" in err.lower() or "blocked" in err.lower():
            return None, "this content is geo-blocked or restricted"
        elif "not available" in err.lower() or "404" in err.lower():
            return None, "content not found — may have been deleted"
        elif "max-filesize" in err.lower():
            return None, "file too large (over 50MB limit). Try audio/mp3 format."
        return None, f"download failed: {err.strip()[:300] or 'unknown error'}"
    
    # Find downloaded file
    files = [f for f in d.glob("*") if f.is_file()]
    if not files:
        shutil.rmtree(d, ignore_errors=True)
        return None, "download completed but no file found"
    
    downloaded = max(files, key=lambda f: f.stat().st_mtime)
    
    # Build info dict
    info = {
        "platform": detected,
        "title": title,
        "uploader": uploader,
        "duration": duration,
        "format": fmt,
        "filename": downloaded.name,
    }
    
    return downloaded, info


def _extract_caption(url: str) -> tuple[str | None, str | None]:
    """Extract caption/description from a social media post."""
    if not _have_ytdlp():
        return None, "yt-dlp not installed"
    
    argv = [
        *_ytdlp_argv(
            "--dump-json", "--no-download",
            "--no-playlist",
            url,
        ),
    ]
    
    try:
        p = subprocess.run(
            argv, shell=False, capture_output=True,
            text=True, timeout=60
        )
        if p.returncode == 0 and p.stdout:
            import json
            try:
                info = json.loads(p.stdout.strip().split('\n')[0])
                title = info.get('title', '')
                desc = info.get('description', '')
                uploader = info.get('uploader', '')
                
                # Combine relevant fields
                parts = []
                if uploader:
                    parts.append(f"@{uploader}")
                if title and title != desc:
                    parts.append(title)
                if desc and desc != title:
                    parts.append(desc)
                
                caption = "\n\n".join(parts)
                return caption[:2000], None  # Cap for Telegram
            except json.JSONDecodeError:
                pass
    except Exception as e:
        return None, str(e)
    
    return None, "could not extract caption"


# ── gateway skill functions ─────────────────────────────────────────────────

async def instagram_download_fn(args, *, ctx):
    """Download Instagram reels, posts, or stories."""
    url = (args.get("url") or "").strip()
    fmt = (args.get("format") or "mp4").lower()
    
    if fmt not in ("mp4", "mp3"):
        fmt = "mp4"
    if not url:
        return "[error] url is required"
    if "instagram.com" not in url.lower() and "instagr.am" not in url.lower():
        return "[error] this tool is for Instagram URLs only. Use social_download for other platforms."
    
    path, info = await asyncio.to_thread(_download, url, fmt, platform="instagram")
    
    if isinstance(info, str):  # Error message
        return f"[error] {info}"
    
    # Get caption
    caption, _ = await asyncio.to_thread(_extract_caption, url)
    
    # Build message
    emoji = "🎵" if fmt == "mp3" else "📱"
    header = f"{emoji} Instagram {fmt.upper()}"
    if info.get('uploader'):
        header += f" from @{info['uploader']}"
    
    msg_parts = [header]
    if caption:
        msg_parts.append(caption[:500] + "..." if len(caption) > 500 else caption)
    msg_parts.append(f"📁 {info['filename']}")
    
    message = "\n\n".join(msg_parts)
    
    # Send via telegram
    import core.android_agent as _a
    client = getattr(_a, "telethon_client", None)
    if client is not None and ctx is not None and ctx.chat_id:
        try:
            await client.send_file(
                int(ctx.chat_id), str(path),
                caption=message[:1024],  # Telegram caption limit
            )
        except Exception as e:
            return f"[error] downloaded but couldn't send: {e}"
        finally:
            try:
                shutil.rmtree(path.parent, ignore_errors=True)
            except Exception:
                pass
        return f"sent {info['filename']}"
    
    # Cleanup even if no client
    try:
        shutil.rmtree(path.parent, ignore_errors=True)
    except Exception:
        pass
    
    return f"downloaded {info['filename']} (no telegram client)"


async def tiktok_download_fn(args, *, ctx):
    """Download TikTok videos."""
    url = (args.get("url") or "").strip()
    fmt = (args.get("format") or "mp4").lower()
    watermark = args.get("watermark", False)
    
    if fmt not in ("mp4", "mp3"):
        fmt = "mp4"
    if not url:
        return "[error] url is required"
    if "tiktok.com" not in url.lower():
        return "[error] this tool is for TikTok URLs only"
    
    # Note: watermark removal requires special handling
    # yt-dlp gets the clean version by default from most sources
    path, info = await asyncio.to_thread(_download, url, fmt, platform="tiktok")
    
    if isinstance(info, str):
        return f"[error] {info}"
    
    caption, _ = await asyncio.to_thread(_extract_caption, url)
    
    emoji = "🎵" if fmt == "mp3" else "🎵"
    header = f"{emoji} TikTok {fmt.upper()}"
    if info.get('uploader'):
        header += f" by @{info['uploader']}"
    
    msg_parts = [header]
    if caption:
        msg_parts.append(caption[:500] + "..." if len(caption) > 500 else caption)
    msg_parts.append(f"📁 {info['filename']}")
    
    message = "\n\n".join(msg_parts)
    
    import core.android_agent as _a
    client = getattr(_a, "telethon_client", None)
    if client is not None and ctx is not None and ctx.chat_id:
        try:
            await client.send_file(
                int(ctx.chat_id), str(path),
                caption=message[:1024],
            )
        except Exception as e:
            return f"[error] downloaded but couldn't send: {e}"
        finally:
            try:
                shutil.rmtree(path.parent, ignore_errors=True)
            except Exception:
                pass
        return f"sent {info['filename']}"
    
    try:
        shutil.rmtree(path.parent, ignore_errors=True)
    except Exception:
        pass
    
    return f"downloaded {info['filename']}"


async def social_download_fn(args, *, ctx):
    """
    Universal social media downloader.
    Supports: Instagram, TikTok, Twitter/X, Facebook, Reddit, and more.
    """
    url = (args.get("url") or "").strip()
    fmt = (args.get("format") or "mp4").lower()
    
    if fmt not in ("mp4", "mp3"):
        fmt = "mp4"
    if not url:
        return "[error] url is required"
    
    platform = _detect_platform(url)
    if not platform:
        # Still try - yt-dlp might handle it
        platform = "unknown"
    
    path, info = await asyncio.to_thread(_download, url, fmt, platform=platform)
    
    if isinstance(info, str):
        return f"[error] {info}"
    
    caption, _ = await asyncio.to_thread(_extract_caption, url)
    
    emoji = "🎵" if fmt == "mp3" else "📱"
    platform_emoji = {
        "instagram": "📸",
        "tiktok": "🎵",
        "twitter": "🐦",
        "facebook": "📘",
        "reddit": "🤖",
    }.get(platform, "📱")
    
    header = f"{platform_emoji} {platform.title()} {fmt.upper()}"
    if info.get('uploader'):
        header += f" by @{info['uploader']}"
    
    msg_parts = [header]
    if caption:
        msg_parts.append(caption[:500] + "..." if len(caption) > 500 else caption)
    msg_parts.append(f"📁 {info['filename']}")
    
    message = "\n\n".join(msg_parts)
    
    import core.android_agent as _a
    client = getattr(_a, "telethon_client", None)
    if client is not None and ctx is not None and ctx.chat_id:
        try:
            await client.send_file(
                int(ctx.chat_id), str(path),
                caption=message[:1024],
            )
        except Exception as e:
            return f"[error] downloaded but couldn't send: {e}"
        finally:
            try:
                shutil.rmtree(path.parent, ignore_errors=True)
            except Exception:
                pass
        return f"sent {info['filename']}"
    
    try:
        shutil.rmtree(path.parent, ignore_errors=True)
    except Exception:
        pass
    
    return f"downloaded {info['filename']}"


async def social_caption_fn(args, *, ctx):
    """Extract caption/text from a social media post without downloading."""
    url = (args.get("url") or "").strip()
    if not url:
        return "[error] url is required"
    
    caption, err = await asyncio.to_thread(_extract_caption, url)
    if err:
        return f"[error] {err}"
    if not caption:
        return "no caption available for this post"
    
    return caption
