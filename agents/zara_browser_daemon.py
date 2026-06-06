"""
zara_browser_daemon.py — Zara OS1 Laptop Browser Control Daemon
=============================================================
Runs a persistent, ultra-low-latency Playwright Chromium instance
on the laptop and provides a lightweight HTTP API for Zara to control it.
"""

import asyncio
import base64
import json
import logging
import os
import sys
from aiohttp import web
from playwright.async_api import async_playwright

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("ZaraBrowserDaemon")

# Global browser instances
playwright_instance = None
browser_instance = None
context_instance = None
page_instance = None

# Track interactive elements to assign dynamic indices
interactive_elements_cache = {}


async def get_or_create_browser(headed: bool = True):
    global playwright_instance, browser_instance, context_instance, page_instance
    if playwright_instance is None:
        logger.info("Initializing Playwright...")
        playwright_instance = await async_playwright().start()
    if browser_instance is None:
        logger.info(f"Launching Chromium (headed={headed})...")
        browser_instance = await playwright_instance.chromium.launch(
            headless=not headed,
            args=["--disable-blink-features=AutomationControlled"]
        )
        context_instance = await browser_instance.new_context(
            viewport={"width": 1280, "height": 720},
            user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page_instance = await context_instance.new_page()
    return page_instance


async def extract_interactive_elements(page):
    """
    Extracts only interactive DOM elements (buttons, inputs, links)
    to build a highly compressed, token-friendly representation.
    """
    global interactive_elements_cache
    interactive_elements_cache.clear()
    
    # Query all potential interactive elements
    selectors = [
        "a", "button", "input", "select", "textarea",
        "[role='button']", "[role='link']", "[onclick]"
    ]
    elements = await page.query_selector_all(", ".join(selectors))
    
    simplified_tree = []
    index = 0
    
    for element in elements:
        # Check if the element is visible and enabled
        if not await element.is_visible():
            continue
            
        tag_name = await element.evaluate("el => el.tagName.toLowerCase()")
        
        # Extract meaningful text, labels, or placeholders
        text = await element.inner_text()
        text = text.strip().replace("\n", " ")[:60]
        
        if not text:
            text = await element.get_attribute("placeholder") or ""
            text = text.strip()[:60]
        if not text:
            text = await element.get_attribute("aria-label") or ""
            text = text.strip()[:60]
        if not text:
            text = await element.get_attribute("value") or ""
            text = text.strip()[:60]
            
        role = await element.get_attribute("role") or ""
        
        # Deduce friendly description
        label = f"<{tag_name}"
        if role:
            label += f" role='{role}'"
        label += f">"
        if text:
            label += f" \"{text}\""
            
        interactive_elements_cache[index] = element
        simplified_tree.append(f"[{index}] {label}")
        index += 1
        
    return "\n".join(simplified_tree)


# ── REST API Endpoints ────────────────────────────────────────────────────────

routes = web.RouteTableDef()


@routes.get("/ping")
async def ping(request):
    return web.json_response({"status": "alive", "browser_active": page_instance is not None})


@routes.post("/navigate")
async def navigate(request):
    try:
        data = await request.json()
        url = data.get("url")
        headed = data.get("headed", True)
        if not url:
            return web.json_response({"status": "error", "message": "Missing URL"}, status=400)
            
        page = await get_or_create_browser(headed=headed)
        logger.info(f"Navigating to {url}")
        await page.goto(url, wait_until="load", timeout=30000)
        
        dom = await extract_interactive_elements(page)
        return web.json_response({"status": "ok", "message": f"Navigated to {url}", "dom": dom})
    except Exception as e:
        logger.error(f"Navigation error: {e}")
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@routes.get("/state")
async def state(request):
    try:
        if page_instance is None:
            return web.json_response({"status": "error", "message": "No active browser session"}, status=400)
            
        dom = await extract_interactive_elements(page_instance)
        
        # Take a highly compressed, low-res screenshot for visual grounding
        screenshot_bytes = await page_instance.screenshot(type="jpeg", quality=40)
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")
        
        url = page_instance.url
        title = await page_instance.title()
        
        return web.json_response({
            "status": "ok",
            "url": url,
            "title": title,
            "dom": dom,
            "screenshot": screenshot_b64
        })
    except Exception as e:
        logger.error(f"Error capturing state: {e}")
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@routes.post("/action")
async def action(request):
    try:
        data = await request.json()
        action_type = data.get("action")  # click, type, key, scroll, clear
        index = data.get("index")
        text = data.get("text", "")
        key = data.get("key", "")
        
        if page_instance is None:
            return web.json_response({"status": "error", "message": "No active browser session"}, status=400)
            
        element = None
        if index is not None:
            element = interactive_elements_cache.get(int(index))
            if not element:
                return web.json_response({"status": "error", "message": f"Invalid element index: {index}"}, status=400)
                
        logger.info(f"Executing action: {action_type} on index {index}")
        
        if action_type == "click":
            await element.click()
        elif action_type == "type":
            await element.fill(text)
        elif action_type == "clear":
            await element.fill("")
        elif action_type == "key":
            if element:
                await element.press(key)
            else:
                await page_instance.keyboard.press(key)
        elif action_type == "scroll":
            direction = data.get("direction", "down")
            if direction == "down":
                await page_instance.evaluate("window.scrollBy(0, 400)")
            else:
                await page_instance.evaluate("window.scrollBy(0, -400)")
        else:
            return web.json_response({"status": "error", "message": f"Unsupported action: {action_type}"}, status=400)
            
        # Give page brief moment to settle
        await asyncio.sleep(0.8)
        
        # Get new page state
        dom = await extract_interactive_elements(page_instance)
        return web.json_response({
            "status": "ok",
            "message": "Action executed successfully",
            "dom": dom
        })
    except Exception as e:
        logger.error(f"Action execution error: {e}")
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@routes.post("/close")
async def close(request):
    global playwright_instance, browser_instance, context_instance, page_instance
    try:
        logger.info("Closing browser session...")
        if browser_instance:
            await browser_instance.close()
        if playwright_instance:
            await playwright_instance.stop()
            
        playwright_instance = None
        browser_instance = None
        context_instance = None
        page_instance = None
        interactive_elements_cache.clear()
        
        return web.json_response({"status": "ok", "message": "Browser session closed successfully"})
    except Exception as e:
        logger.error(f"Close error: {e}")
        return web.json_response({"status": "error", "message": str(e)}, status=500)


async def main():
    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    
    # Run on port 8095 to avoid conflicts
    port = 8095
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logger.info(f"🌐 Zara OS1 Laptop Browser Control Daemon listening on 0.0.0.0:{port}")
    
    # Keep running forever
    while True:
        await asyncio.sleep(3600)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Daemon stopped by user.")
