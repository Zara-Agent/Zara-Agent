"""core/render_check.py — load the page, run its JS, and ask what is visible.

Rhea's verification is structural: greps, tag balance, byte counts. On
2026-08-19 she shipped a portfolio whose every section computed to
opacity:0 — the IntersectionObserver was wired to an empty NodeList before
the class that hides them was added, so nothing was ever revealed. A blank
white page. Every check she ran passed, because the markup was well-formed
and balanced. The bug was only visible to an eye.

She has no eye. This is one.

Two earlier attempts failed and are worth recording so they are not retried:

  chromium            installed, but a broken launcher — /usr/lib/chromium/
                      chromium does not exist, so `which chromium` succeeds
                      and running it fails.
  firefox --screenshot renders headless and does execute JS, but screenshots
                      before the DOMContentLoaded handler settles. Measured
                      against the ACTUAL blank build it reported 1094 colours
                      and 4.46% ink — a confident PASS on the exact bug. A
                      gate that certifies blank pages is worse than no gate.

So: real geckodriver, real page load, wait for the observers to run, scroll
the document the way a person would, and then ask the DOM how much text is
actually visible. Measured on the two real builds:

    the build she called success -> 0 visible chars of 4246
    the build after the fix      -> all sections revealed on scroll

Costs nothing at rest: the driver only starts when an agent actually
produced markup.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

GECKODRIVER = os.environ.get(
    "ZARA_GECKODRIVER", os.path.expanduser("~/.local/bin/geckodriver"))
RENDER_TIMEOUT_S = int(os.environ.get("ZARA_RENDER_TIMEOUT", "90"))
VIEWPORT = (1280, 900)

#: A page with real content that shows almost none of it is broken. The
#: threshold is deliberately generous — a scroll-reveal design legitimately
#: shows only its first screen before scrolling, and this runs AFTER
#: scrolling, so anything still hidden is hidden for good.
MIN_VISIBLE_RATIO = 0.30
#: Below this much text total there is nothing meaningful to judge.
MIN_TEXT_CHARS = 200


def available() -> bool:
    return bool(shutil.which("firefox")) and Path(GECKODRIVER).is_file()


_PROBE_JS = """
const all = document.body.innerText.trim().length;
const vis = Array.from(document.querySelectorAll('body *'))
  .filter(el => {
    if (!el.innerText || !el.innerText.trim()) return false;
    if (el.children.length) return false;          // leaves only, no double count
    const s = getComputedStyle(el);
    if (s.opacity === '0' || s.visibility === 'hidden' || s.display === 'none')
        return false;
    let p = el.parentElement;
    while (p) {                                     // inherited hiding
      const ps = getComputedStyle(p);
      if (ps.opacity === '0' || ps.visibility === 'hidden' || ps.display === 'none')
          return false;
      p = p.parentElement;
    }
    return true;
  })
  .reduce((n, el) => n + el.innerText.trim().length, 0);
return {all: all, visible: vis,
        sections: Array.from(document.querySelectorAll('section'))
                       .map(s => getComputedStyle(s).opacity)};
"""


def inspect(html_path, *, viewport=VIEWPORT, settle_s: float = 2.0) -> dict | None:
    """Load, settle, scroll, and report what is visible. None if we cannot look."""
    if not available():
        logger.info("render_check: firefox/geckodriver unavailable; skipping")
        return None
    src = Path(html_path).resolve()
    if not src.is_file():
        return None
    try:
        import time
        from selenium import webdriver
        from selenium.webdriver.firefox.options import Options
        from selenium.webdriver.firefox.service import Service
    except Exception as e:  # noqa: BLE001
        logger.info("render_check: selenium unavailable (%s)", e)
        return None

    opts = Options()
    opts.add_argument("--headless")
    opts.add_argument(f"--width={viewport[0]}")
    opts.add_argument(f"--height={viewport[1]}")
    driver = None
    try:
        driver = webdriver.Firefox(
            options=opts, service=Service(executable_path=GECKODRIVER))
        driver.set_page_load_timeout(RENDER_TIMEOUT_S)
        driver.get(src.as_uri())
        time.sleep(settle_s)
        # Scroll the whole document so anything gated on scroll gets its
        # chance; what is still hidden afterwards is hidden for good.
        driver.execute_script(
            "let y=0;const h=document.body.scrollHeight;"
            "const t=setInterval(()=>{y+=400;window.scrollTo(0,y);"
            "if(y>h){clearInterval(t);window.scrollTo(0,0);}},30);")
        time.sleep(min(4.0, max(1.5, settle_s)))
        return driver.execute_script(_PROBE_JS)
    except Exception as e:  # noqa: BLE001
        logger.warning("render_check: inspect failed for %s: %s", src.name, e)
        return None
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:  # noqa: BLE001
                pass


def check(html_path) -> dict:
    """Render and judge. ``ok`` is True when content is visible AND also when
    we simply could not look — an inconclusive check must never accuse the
    coder or block a delivery. ``conclusive`` separates the two."""
    verdict = {"ok": True, "conclusive": False, "reason": "not checked",
               "metrics": None, "path": str(html_path)}
    m = inspect(html_path)
    if m is None:
        verdict["reason"] = "could not render (no driver, or the load failed)"
        return verdict
    verdict["metrics"] = m
    verdict["conclusive"] = True
    total, vis = int(m.get("all") or 0), int(m.get("visible") or 0)
    if total < MIN_TEXT_CHARS:
        verdict["reason"] = f"only {total} chars of text; nothing to judge"
        return verdict
    ratio = vis / total if total else 0.0
    if ratio < MIN_VISIBLE_RATIO:
        verdict["ok"] = False
        verdict["reason"] = (
            f"page renders {'BLANK' if vis == 0 else 'mostly hidden'} — "
            f"{vis} of {total} characters visible after scrolling "
            f"({ratio*100:.0f}%); section opacities {m.get('sections')}")
    else:
        verdict["reason"] = (
            f"{vis} of {total} characters visible after scrolling "
            f"({ratio*100:.0f}%)")
    return verdict


def describe(verdict: dict) -> str:
    p = Path(verdict.get("path", "?")).name
    return f"[render {'ok' if verdict.get('ok') else 'FAIL'}] {p}: {verdict.get('reason')}"
