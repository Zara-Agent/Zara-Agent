import os
import sys
from mcp.server.fastmcp import FastMCP

# Ensure the 'friday' directory is in the import path so tools can be loaded
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tools.web import search_web, fetch_url, get_world_news
from tools.system import get_current_time, get_system_info
from tools.android import (
    take_android_screenshot,
    android_tap,
    android_swipe,
    android_type,
    android_keyevent,
    android_launch_app
)

# Initialize FastMCP Server
mcp = FastMCP("Friday")

# ── Web Tools ────────────────────────────────────────────────────────────────
@mcp.tool()
def web_search(query: str) -> str:
    """
    Search the web using DuckDuckGo (completely free, unlimited, no API key required).
    Ideal for retrieving current, real-time facts and info.
    """
    return search_web(query)

@mcp.tool()
def fetch_webpage(url: str) -> str:
    """
    Fetch and extract the readable text content of a specific web URL.
    Ideal for reading details from a search result link.
    """
    return fetch_url(url)

@mcp.tool()
def get_news(category: str = "general") -> str:
    """
    Get top world news stories from trusted RSS feeds (categories: general, business, technology, science).
    """
    return get_world_news(category)

# ── System Tools ─────────────────────────────────────────────────────────────
@mcp.tool()
def current_time() -> str:
    """
    Get the current local time, date, and timezone info.
    """
    return get_current_time()

@mcp.tool()
def system_diagnostics() -> str:
    """
    Get CPU load, memory utilization, platform info, and diagnostic status.
    """
    return get_system_info()

# ── Android Mobile Agent Tools ────────────────────────────────────────────────
@mcp.tool()
def mobile_screenshot() -> str:
    """
    Capture the current screen of the connected Android device and return the image file path.
    Essential for visually understanding what app or view is active on screen.
    """
    return take_android_screenshot()

@mcp.tool()
def mobile_tap(x: int, y: int) -> str:
    """
    Simulate a tap gesture at coordinate (x, y) on the Android screen.
    Ideal for clicking buttons, input fields, icons, or navigation links.
    """
    return android_tap(x, y)

@mcp.tool()
def mobile_swipe(x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> str:
    """
    Simulate a swipe gesture on the screen from (x1, y1) to (x2, y2).
    Ideal for scrolling, sliding toggles, or pulling down the notification shade.
    """
    return android_swipe(x1, y1, x2, y2, duration_ms)

@mcp.tool()
def mobile_type(text: str) -> str:
    """
    Simulate typing the specified text into the currently focused input field.
    """
    return android_type(text)

@mcp.tool()
def mobile_keyevent(key_code: int) -> str:
    """
    Simulate pressing a hardware key. Common keys:
    - 3: HOME
    - 4: BACK
    - 187: APP_SWITCH (recent apps list)
    - 26: POWER
    - 82: MENU
    """
    return android_keyevent(key_code)

@mcp.tool()
def mobile_launch_app(package_name: str) -> str:
    """
    Launch an application on the Android device using its package identifier.
    Common packages:
    - 'com.whatsapp': WhatsApp
    - 'com.android.chrome': Chrome
    - 'com.google.android.youtube': YouTube
    - 'com.google.android.apps.maps': Google Maps
    - 'com.google.android.gm': Gmail
    """
    return android_launch_app(package_name)

if __name__ == "__main__":
    mcp.run()
