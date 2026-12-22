"""tools/browser_tools.py — a real browser the agents can drive.

Zara could already FETCH a page (web_fetch, requests) but not RENDER one.
That gap is why "read this site" failed on anything client-rendered: an SPA
returns a near-empty shell to requests, and she would report the shell as
the content — confidently, and wrongly. It is also why she could not check
her own work: the coder shipped a portfolio whose every section computed to
opacity:0 and every structural check passed.

core/render_check.py already installed and proved the expensive part
(firefox + geckodriver on aarch64, selenium). This exposes it as tools.

Deliberately narrow. Not a browsing agent, not a session, not a click-path
recorder — three read-mostly verbs that answer the questions that actually
come up:

    browser_read       what does this page say AFTER its JavaScript runs
    browser_screenshot what does it LOOK like (delivered as a preview link)
    browser_query      pull specific values out with a CSS selector

Each call is a fresh browser that is always torn down. No shared session,
so one agent's page cannot leak into another's, and a crashed page cannot
poison later calls. It costs a process start per call; that is the right
trade for a tool used occasionally rather than in a loop.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

NAV_TIMEOUT_S = int(os.environ.get("ZARA_BROWSER_TIMEOUT", "90"))
SETTLE_S = float(os.environ.get("ZARA_BROWSER_SETTLE", "2.5"))
MAX_TEXT = 20000
VIEWPORT = (1280, 900)

#: Schemes we will open. file:// is allowed so an agent can check something
#: it just built; everything else is refused rather than silently fetched,
#: because a browser will happily open data: and about: URLs that do things
#: a fetch tool would not.
_ALLOWED_SCHEMES = ("http://", "https://", "file://")


def available() -> bool:
    """Check if browser tools can run (firefox, geckodriver, selenium)."""
    try:
        import selenium  # noqa: F401
    except ImportError:
        return False
    from core import render_check
    return render_check.available()


def _check_url(url: str) -> Optional[str]:
    u = (url or "").strip()
    if not u:
        return "❌ url is required"
    if not u.lower().startswith(_ALLOWED_SCHEMES):
        return (f"❌ refusing {u[:60]!r} — only http, https and file URLs "
                f"are allowed")
    return None


def _driver():
    """A fresh headless Firefox. Caller MUST quit it."""
    from selenium import webdriver
    from selenium.webdriver.firefox.options import Options
    from selenium.webdriver.firefox.service import Service
    from core.render_check import GECKODRIVER
    opts = Options()
    opts.add_argument("--headless")
    opts.add_argument(f"--width={VIEWPORT[0]}")
    opts.add_argument(f"--height={VIEWPORT[1]}")
    d = webdriver.Firefox(options=opts,
                          service=Service(executable_path=GECKODRIVER))
    d.set_page_load_timeout(NAV_TIMEOUT_S)
    return d


def _load(d, url: str):
    import time
    d.get(url)
    time.sleep(SETTLE_S)


def browser_read_fn(args, *, ctx=None) -> str:
    """Rendered text of a page, after its JavaScript has run."""
    url = (args or {}).get("url", "")
    bad = _check_url(url)
    if bad:
        return bad
    if not available():
        return "❌ no browser available on this machine"
    d = None
    try:
        d = _driver()
        _load(d, url)
        title = d.title or ""
        text = d.execute_script("return document.body.innerText") or ""
        text = "\n".join(l.rstrip() for l in text.splitlines() if l.strip())
        clipped = len(text) > MAX_TEXT
        return (f"# {title}\n{d.current_url}\n\n{text[:MAX_TEXT]}"
                + ("\n\n…[truncated]" if clipped else ""))
    except Exception as e:  # noqa: BLE001
        err = f"❌ could not read {url}: {type(e).__name__}: {e}"
        # Hint at fallback for common timeout cases on slow gov sites
        if "timeout" in str(e).lower() or "timed out" in str(e).lower():
            err += "\n💡 This site may be too slow for browser_read. Try 'scrape' or 'web_fetch' for static content instead."
        return err
    finally:
        if d is not None:
            try:
                d.quit()
            except Exception:  # noqa: BLE001
                pass


def browser_query_fn(args, *, ctx=None) -> str:
    """Text of every element matching a CSS selector."""
    a = args or {}
    url, sel = a.get("url", ""), (a.get("selector") or "").strip()
    bad = _check_url(url)
    if bad:
        return bad
    if not sel:
        return "❌ selector is required"
    if not available():
        return "❌ no browser available on this machine"
    limit = max(1, min(int(a.get("limit", 30) or 30), 200))
    d = None
    try:
        d = _driver()
        _load(d, url)
        rows = d.execute_script(
            "return Array.from(document.querySelectorAll(arguments[0]))"
            ".slice(0, arguments[1]).map(e => (e.innerText||e.textContent||'')"
            ".trim()).filter(Boolean)", sel, limit)
        if not rows:
            return f"no elements matched {sel!r} on {url}"
        return "\n".join(f"{i+1}. {r[:400]}" for i, r in enumerate(rows))
    except Exception as e:  # noqa: BLE001
        err = f"❌ query failed on {url}: {type(e).__name__}: {e}"
        if "timeout" in str(e).lower() or "timed out" in str(e).lower():
            err += "\n💡 This site may be too slow for browser_query. Try 'scrape' or 'web_fetch' for static content instead."
        return err
    finally:
        if d is not None:
            try:
                d.quit()
            except Exception:  # noqa: BLE001
                pass


def browser_screenshot_fn(args, *, ctx=None) -> str:
    """Screenshot a page and hand back a link that shows it.

    Returns a link rather than a path: a path is useless on a phone, which
    is the whole reason the preview layer exists.
    """
    a = args or {}
    url = a.get("url", "")
    bad = _check_url(url)
    if bad:
        return bad
    if not available():
        return "❌ no browser available on this machine"
    base = os.environ.get("ZARA_ARTIFACT_DIR")
    if not base:
        # the Pi layout when it is there, else under this install's data dir
        from core.config import DATA_DIR
        base = os.path.join("/opt/zara-data" if os.path.isdir("/opt/zara-data")
                            else str(DATA_DIR), "zara_artifacts")
    out = Path(base) / "screenshots"
    d = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        png = out / (tempfile.mktemp(dir="", prefix="shot_", suffix=".png"))
        d = _driver()
        _load(d, url)
        if a.get("full_page"):
            h = d.execute_script("return document.body.scrollHeight") or 900
            d.set_window_size(VIEWPORT[0], min(int(h) + 120, 6000))
            import time
            time.sleep(0.4)
        d.save_screenshot(str(png))
        if not png.is_file() or png.stat().st_size == 0:
            return f"❌ screenshot of {url} produced no image"
        size = png.stat().st_size
        try:
            from core import filelinks
            link = filelinks.preview(str(png)) or filelinks.share(str(png))
        except Exception:  # noqa: BLE001
            link = None
        return (f"📸 {d.title or url} ({size // 1024} KB)\n"
                + (f"▶️ {link}" if link else f"saved to {png}"))
    except Exception as e:  # noqa: BLE001
        err = f"❌ screenshot failed for {url}: {type(e).__name__}: {e}"
        if "timeout" in str(e).lower() or "timed out" in str(e).lower():
            err += "\n💡 This site may be too slow for browser_screenshot. Try 'scrape' or 'web_fetch' for static content instead."
        return err
    finally:
        if d is not None:
            try:
                d.quit()
            except Exception:  # noqa: BLE001
                pass


def build_skills(Skill) -> list:
    """The three browser skills, or [] when no browser is installed."""
    if not available():
        logger.info("browser tools: no firefox/geckodriver; not registering")
        return []
    url_prop = {"url": {"type": "string",
                        "description": "http(s) or file URL to open"}}
    return [
        Skill("browser_read",
              "Open a page in a REAL browser and return its text AFTER "
              "JavaScript runs. Use this instead of web_fetch when a site is "
              "client-rendered (a React/Vue/Next app, a dashboard, anything "
              "that looks empty to a plain fetch), or when you must see what "
              "a user would actually see. Slower than web_fetch — prefer "
              "web_fetch for static pages and APIs.",
              {"properties": url_prop, "required": ["url"]},
              browser_read_fn, category="web", always_on=False,
              tags=["browser", "render", "spa", "web"]),
        Skill("browser_query",
              "Open a page in a real browser and return the text of every "
              "element matching a CSS selector. Use when you need specific "
              "values (prices, rows, headings) rather than the whole page.",
              {"properties": {**url_prop,
                              "selector": {"type": "string",
                                           "description": "CSS selector"},
                              "limit": {"type": "integer", "default": 30}},
               "required": ["url", "selector"]},
              browser_query_fn, category="web", always_on=False,
              tags=["browser", "scrape", "css", "web"]),
        Skill("browser_screenshot",
              "Screenshot a page in a real browser and return a link that "
              "shows the image. Use when Owner asks what a page LOOKS like, "
              "or to check a page you just built renders correctly.",
              {"properties": {**url_prop,
                              "full_page": {"type": "boolean", "default": False,
                                            "description": "capture the whole "
                                            "scrollable page, not just the "
                                            "first screen"}},
               "required": ["url"]},
              browser_screenshot_fn, category="web", always_on=False,
              tags=["browser", "screenshot", "visual", "web"]),
    ]
