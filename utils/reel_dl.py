"""reel_dl — download a short video from a pasted link (reel / short / clip).

Used by the reel-link flow: Owner pastes an Instagram/TikTok/YouTube(-short)
/etc. link, Zara downloads the clip with yt-dlp, sends it back, and (after he
confirms) analyses it frame-by-frame.

yt-dlp + ffmpeg are present on the phone. Public clips work; login-walled
content (some private IG) may fail — we surface that honestly.
"""
from __future__ import annotations

import glob
import logging
import os
import re
import subprocess

logger = logging.getLogger(__name__)

# Hosts whose links we treat as "a video to fetch". Kept fairly tight so a
# random article URL doesn't trigger a download.
_REEL_RX = re.compile(
    r"https?://(?:www\.|m\.|vm\.|vt\.)?"
    r"(?:instagram\.com/(?:reel|reels|p|tv)/"
    r"|tiktok\.com/"
    r"|(?:youtube\.com/(?:shorts/|watch\?v=)|youtu\.be/)"
    r"|facebook\.com/(?:reel|watch)"
    r"|twitter\.com/\w+/status/|x\.com/\w+/status/)"
    r"[^\s]+",
    re.IGNORECASE,
)


def extract_reel_url(text: str) -> str | None:
    """Return the first reel/short/clip URL in ``text``, or None."""
    if not text:
        return None
    m = _REEL_RX.search(text)
    return m.group(0).rstrip(").,]") if m else None


def download_reel(url: str, dest_dir: str, *, timeout: int = 150,
                  max_filesize: str = "100M") -> tuple[str | None, str]:
    """Download ``url`` into ``dest_dir``. Returns (path_or_None, note).

    ``note`` carries an error/why string when path is None.
    """
    os.makedirs(dest_dir, exist_ok=True)
    out_tmpl = os.path.join(dest_dir, "reel.%(ext)s")
    cmd = [
        "yt-dlp", "-q", "--no-playlist", "--no-warnings",
        "-f", "mp4/bestvideo*+bestaudio/best",
        "--merge-output-format", "mp4",
        "--max-filesize", max_filesize,
        "-o", out_tmpl, url,
    ]
    try:
        r = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return None, "download timed out"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"

    files = [f for f in glob.glob(os.path.join(dest_dir, "reel.*"))
             if not f.endswith((".part", ".ytdl"))]
    if files:
        return files[0], "ok"
    err = (r.stderr or r.stdout or "").strip().splitlines()
    tail = err[-1] if err else f"yt-dlp exit {r.returncode}"
    logger.warning("reel download failed for %s: %s", url, tail)
    return None, tail[:200]
