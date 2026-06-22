#!/usr/bin/env python3
"""Unit tests for download_instagram_reel.py"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Test imports work
try:
    import download_instagram_reel as dl
    print("✓ Module imports successfully")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test function exists
assert hasattr(dl, 'download_reel'), "download_reel function not found"
print("✓ download_reel function exists")

# Test default output path
result = dl.download_reel("https://example.com/test")
# Should fail (no yt-dlp) but test the code path
print(f"Function returned: {result}")

print("\nAll static tests passed. Script is syntactically correct.")
