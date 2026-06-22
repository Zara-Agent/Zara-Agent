#!/usr/bin/env python3
"""Download videos using yt-dlp."""
import argparse
import subprocess
import sys
from pathlib import Path


def download(url: str, output_path: str | None = None) -> str:
    """Download video from URL using yt-dlp.
    
    Args:
        url: Video URL (YouTube, Instagram, etc.)
        output_path: Optional output file path. If not provided, yt-dlp picks.
        
    Returns:
        Path to downloaded file.
    """
    cmd = ["yt-dlp", "--no-warnings", "-q"]
    
    if output_path:
        cmd.extend(["-o", output_path])
    else:
        cmd.extend(["-o", "%(title)s.%(ext)s"])
    
    cmd.append(url)
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr}")
    
    # Find the downloaded file
    if output_path and Path(output_path).exists():
        return output_path
    
    # yt-dlp outputs the filename on stdout when done
    lines = result.stdout.strip().split("\n")
    for line in lines:
        if Path(line).exists():
            return line
    
    # Fallback: look for recent video files
    cwd = Path.cwd()
    videos = sorted(cwd.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if videos:
        return str(videos[0])
    
    raise FileNotFoundError("Download completed but file not found")


def main():
    parser = argparse.ArgumentParser(description="Download video using yt-dlp")
    parser.add_argument("url", help="Video URL to download")
    parser.add_argument("-o", "--output", help="Output file path")
    args = parser.parse_args()
    
    try:
        path = download(args.url, args.output)
        print(path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
