#!/usr/bin/env python3
"""
Download Instagram reel using yt-dlp.
Usage: python download_instagram_reel.py <URL> [output_filename]
"""
import sys
import subprocess
import os

def download_reel(url, output_path=None):
    """Download Instagram reel to specified path."""
    
    if not output_path:
        output_path = "reel_video.mp4"
    
    # Ensure output directory exists
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    
    # yt-dlp command optimized for Instagram reels
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--no-check-certificates",
        "--user-agent", "Mozilla/5.0 (Linux; Android 10; SM-G975F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36",
        "-o", output_path,
        "--format", "best[ext=mp4]/best",
        url
    ]
    
    print(f"Downloading from: {url}")
    print(f"Output: {output_path}")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("\n✓ Download successful!")
        print(result.stdout)
        
        # Verify file exists and get size
        if os.path.exists(output_path):
            size = os.path.getsize(output_path)
            print(f"\nFile saved: {output_path}")
            print(f"Size: {size / (1024*1024):.2f} MB")
            return output_path
        else:
            print("Error: File not found after download")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Download failed!")
        print(f"Exit code: {e.returncode}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        return None
    except FileNotFoundError:
        print("Error: yt-dlp not found. Install with: pip install yt-dlp")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python download_instagram_reel.py <URL> [output_filename]")
        print("Example: python download_instagram_reel.py 'https://www.instagram.com/reel/ABC123/' my_video.mp4")
        sys.exit(1)
    
    url = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "reel_video.mp4"
    
    result = download_reel(url, output)
    sys.exit(0 if result else 1)
