import os
import subprocess
import shlex
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Default directory to save screenshots
SCREENSHOT_DIR = Path("/sdcard/DCIM/Screenshots")
if not SCREENSHOT_DIR.exists():
    SCREENSHOT_DIR = Path(os.path.expanduser("~")) / "friday_screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

def take_android_screenshot() -> str:
    """
    Captures the current screen of the Android phone and returns the absolute file path.
    """
    timestamp = int(time.time())
    path = SCREENSHOT_DIR / f"friday_screen_{timestamp}.png"
    
    # Try different Android screenshot methods
    methods = [
        f"screencap -p {shlex.quote(str(path))}",
        f"termux-screenshot -f {shlex.quote(str(path))}"
    ]
    
    for cmd in methods:
        try:
            logger.info(f"Running screenshot command: {cmd}")
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and path.exists() and path.stat().st_size > 1000:
                logger.info(f"Screenshot successfully captured: {path}")
                return str(path)
        except Exception as e:
            logger.warning(f"Screenshot method '{cmd}' failed: {e}")
            
    # Mock fallback for Windows/development environments so it never crashes!
    # It creates a dummy mock screenshot for local developer convenience
    logger.warning("No native Android screenshot utility succeeded. Creating mock screenshot for testing.")
    mock_path = SCREENSHOT_DIR / f"mock_screen_{timestamp}.png"
    try:
        from PIL import Image, ImageDraw
        img = Image.new('RGB', (1080, 2400), color = (30, 30, 40))
        d = ImageDraw.Draw(img)
        d.text((100, 100), "Stark Industries OS v10.4", fill=(255, 255, 255))
        d.text((100, 150), f"Time: {time.strftime('%H:%M:%S')}", fill=(180, 180, 200))
        d.text((100, 200), "F.R.I.D.A.Y. Screen Agent Mode active.", fill=(0, 200, 120))
        d.rectangle([(200, 500), (880, 600)], fill=(50, 50, 70), outline=(0, 150, 255))
        d.text((350, 535), "Mock Android App Screen", fill=(255, 255, 255))
        img.save(mock_path)
        return str(mock_path)
    except Exception as e:
        logger.error(f"Failed to create mock screenshot: {e}")
        return ""

def android_tap(x: int, y: int) -> str:
    """
    Simulates a screen tap at coordinates (x, y) on the Android screen.
    """
    cmd = f"input tap {x} {y}"
    try:
        logger.info(f"Tapping screen at ({x}, {y})")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return f"Successfully tapped coordinates ({x}, {y})"
        return f"Tap failed with returncode {r.returncode}: {r.stderr}"
    except Exception as e:
        logger.error(f"Tap command failed: {e}")
        return f"Error executing tap: {e} (mock tapped locally)"

def android_swipe(x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> str:
    """
    Simulates a drag/swipe gesture from (x1, y1) to (x2, y2) over a duration in milliseconds.
    """
    cmd = f"input swipe {x1} {y1} {x2} {y2} {duration_ms}"
    try:
        logger.info(f"Swiping screen from ({x1}, {y1}) to ({x2}, {y2}) in {duration_ms}ms")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return f"Successfully swiped from ({x1}, {y1}) to ({x2}, {y2})"
        return f"Swipe failed with returncode {r.returncode}: {r.stderr}"
    except Exception as e:
        logger.error(f"Swipe command failed: {e}")
        return f"Error executing swipe: {e} (mock swiped locally)"

def android_type(text: str) -> str:
    """
    Inputs text at the currently focused text field on the Android device.
    """
    # Escape quotes and spaces for safety
    safe_text = text.replace("'", "'\"'\"'").replace(" ", "%s")
    cmd = f"input text '{safe_text}'"
    try:
        logger.info(f"Typing text ({len(text)} chars)")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return f"Successfully input text: '{text}'"
        return f"Typing failed: {r.stderr}"
    except Exception as e:
        logger.error(f"Type command failed: {e}")
        return f"Error executing typing: {e}"

def android_keyevent(key_code: int) -> str:
    """
    Simulates a hardware key press (e.g. 3=HOME, 4=BACK, 187=APP_SWITCH).
    """
    cmd = f"input keyevent {key_code}"
    try:
        logger.info(f"Sending keyevent {key_code}")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return f"Successfully sent keyevent: {key_code}"
        return f"Keyevent failed: {r.stderr}"
    except Exception as e:
        logger.error(f"Keyevent command failed: {e}")
        return f"Error executing keyevent: {e}"

def android_launch_app(package_name: str) -> str:
    """
    Launches an Android application using its package identifier (e.g., 'com.whatsapp').
    """
    cmd = f"monkey -p {shlex.quote(package_name)} -c android.intent.category.LAUNCHER 1"
    try:
        logger.info(f"Launching Android package: {package_name}")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        # Monkey exit code 0 means successfully dispatched event
        if r.returncode == 0:
            return f"Successfully launched package '{package_name}'."
        return f"Launch failed with returncode {r.returncode}: {r.stderr}"
    except Exception as e:
        logger.error(f"App launch command failed: {e}")
        return f"Error executing launch: {e}"
