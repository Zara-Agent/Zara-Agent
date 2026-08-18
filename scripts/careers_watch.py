#!/usr/bin/env python3
"""careers_watch — watch SEBI + UIDAI careers pages for AI/ML roles.

Why a workflow and not "ask Zara to check": she hit her 6-round tool cap
trying to do this live (2026-08-17) and returned honestly that she had not
finished. Scraping two government sites, diffing against what was already
seen, and deciding relevance does not fit in a chat turn. It fits in a cron
job that keeps state.

DESIGN NOTES

* Sources are declarative. SEBI's listing URL is confirmed working. UIDAI's
  careers URL is NOT confirmed -- uidai.gov.in is a client-rendered SPA whose
  sitemap advertises a "Career Portal" pointing at careerbeta.uidai.net.in,
  which has no DNS. So the UIDAI source DISCOVERS its own link at runtime
  from the homepage instead of trusting a URL I guessed.

* A source that fails is REPORTED, never skipped silently. A careers watcher
  that quietly stops fetching looks identical to "no new jobs", which is the
  exact failure mode that makes monitoring worthless.

* It notifies. It does not apply. These are government applications with
  logins, OTPs, document uploads and legal declarations; an automated submit
  under Owner's name is not reversible and is not something a script should
  decide. The alert carries the link and the matched text so applying is one
  click away.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
STATE = Path(os.environ.get("CAREERS_STATE",
                            "/opt/zara/.agent_data/careers_seen.json"))
TIMEOUT = int(os.environ.get("CAREERS_TIMEOUT", "45"))

# Deliver through Zara's own Telethon client, not a side bot: the alert
# should arrive in the same thread she talks in, from her, so it lands where
# he already reads instead of in a second chat he has to remember to check.
WEBHOOK = os.environ.get("CAREERS_WEBHOOK",
                         "http://127.0.0.1:8080/deliver/message")
SECRET = os.environ.get("WEBHOOK_SECRET", "")

# What counts as an AI job. Deliberately broad on the first pass -- a false
# positive costs one glance, a miss costs the vacancy.
# Tight on purpose. The first version also matched "technology", "software",
# "digital" and bare "IT", which turned 89 SEBI rows into 28 "hits" -- mostly
# corrigenda and admin notices. A watcher that cries wolf 28 times gets muted,
# and then it may as well not exist.
AI_PAT = re.compile(
    r"(artificial intelligence|machine learning|deep learning|"
    r"data scien(ce|tist)|data analytic|data engineer|"
    r"\bNLP\b|\bLLM\b|generative ai|computer vision|neural network|"
    # SEBI's IT Stream Grade A is the genuinely relevant government route,
    # so it is named explicitly rather than via a bare "IT" match.
    r"information technology stream|\bIT\s+stream)", re.I)

# Rows that are obviously not a vacancy.
NOISE = re.compile(r"(cookie|privacy policy|screen reader|skip to main|"
                   r"terms of use|copyright|sitemap|feedback)", re.I)


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-IN,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        raw = r.read()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def links(html: str, base: str) -> list[tuple[str, str]]:
    """(text, absolute_url) for every anchor with visible text."""
    out = []
    for m in re.finditer(r'<a[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                         html, re.S | re.I):
        href = m.group(1).strip()
        text = re.sub(r"<[^>]+>", " ", m.group(2))
        text = re.sub(r"\s+", " ", text).strip()
        if not text or NOISE.search(text):
            continue
        if href.startswith(("javascript:", "#", "mailto:")):
            continue
        out.append((text, urllib.parse.urljoin(base, href)))
    return out


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------

# Rows on SEBI's vacancies page that are an actual opening rather than nav
# or an archived result sheet.
_SEBI_ROW = re.compile(r"(recruitment|vacanc|appointment|engagement|"
                       r"empanel|hiring|walk.?in|advertisement)", re.I)
_SEBI_OLD = re.compile(r"(result|marks obtained|call letter|answer key|"
                       r"cut.?off|shortlist|corrigendum|declaration of)", re.I)


def src_sebi() -> tuple[list[tuple[str, str]], str | None]:
    """SEBI vacancies.

    The first URL I used here (HomeAction sid=6&ssid=23) returned HTTP 200
    and 26 tidy rows -- of PRESS RELEASES. It looked like it worked. The real
    careers page is linked off sebi.gov.in as doVacancies=yes.
    """
    url = "https://www.sebi.gov.in/sebiweb/about/AboutAction.do?doVacancies=yes"
    html = fetch(url)
    rows = []
    for t, u in links(html, url):
        if len(t) < 25 or not _SEBI_ROW.search(t):
            continue
        if _SEBI_OLD.search(t):      # results/call letters are not openings
            continue
        rows.append((t, u))
    if not rows:
        return [], "SEBI vacancies page fetched but no recruitment rows parsed"
    return rows, None


def src_uidai() -> tuple[list[tuple[str, str]], str | None]:
    """UIDAI, discovering its own careers link.

    uidai.gov.in is client-rendered and its advertised career portal
    (careerbeta.uidai.net.in) does not resolve, so hardcoding a path would
    silently rot. Find a careers-ish link from the homepage, follow it, and
    say so if nothing is found.
    """
    # The discovery below has never once succeeded: uidai.gov.in is an SPA
    # with no anchors in the served HTML, so the source has failed on every
    # run and its own error message asks for a manual URL. Give it one.
    manual = (os.environ.get("CAREERS_UIDAI_URL") or "").strip()
    if manual:
        try:
            sub = fetch(manual)
        except Exception as e:                                 # noqa: BLE001
            return [], f"CAREERS_UIDAI_URL set to {manual} but fetch failed: {e}"
        rows = [(t, u) for t, u in links(sub, manual) if len(t) > 20]
        if not rows:
            return [], (f"CAREERS_UIDAI_URL {manual} fetched but no listing "
                        f"rows parsed — is it the right page?")
        return rows, None

    home = "https://uidai.gov.in/"
    html = fetch(home)
    cand = [(t, u) for t, u in links(html, home)
            if re.search(r"career|recruit|vacanc|job", t + u, re.I)]
    if not cand:
        # The SPA may not expose anchors; fall back to scanning raw text for
        # a career-looking path.
        paths = set(re.findall(r'["\'](/[a-z0-9\-/]*(?:career|recruit|vacanc)[a-z0-9\-/]*)["\']',
                               html, re.I))
        cand = [(p, urllib.parse.urljoin(home, p)) for p in list(paths)[:5]]
    if not cand:
        return [], ("no careers link found on uidai.gov.in — the site is "
                    "client-rendered; needs a manual URL")
    text, url = cand[0]
    try:
        sub = fetch(url)
    except Exception as e:                                     # noqa: BLE001
        return [], f"found careers link {url} but could not fetch it: {e}"
    rows = [(t, u) for t, u in links(sub, url) if len(t) > 20]
    if not rows:
        rows = [(text, url)]
    return rows, None


SOURCES = {"SEBI": src_sebi, "UIDAI": src_uidai}


# --------------------------------------------------------------------------

def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:                                          # noqa: BLE001
        return {}


def save_state(seen: set[str], errsig: str) -> None:
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(
            {"seen": sorted(seen), "errsig": errsig,
             "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    except Exception as e:                                     # noqa: BLE001
        print(f"[warn] could not save state: {e}", file=sys.stderr)


def key(src: str, text: str, url: str) -> str:
    return hashlib.sha1(f"{src}|{text[:120]}|{url}".encode()).hexdigest()[:16]


def notify(msg: str) -> bool:
    """Send via the live bot's /deliver/message, so it comes from Zara.

    Opening a second Telegram client on the same session would risk
    invalidating the one the whole bot runs on, which is why the live process
    owns sending and this only asks it to.
    """
    if not SECRET:
        print("[warn] WEBHOOK_SECRET unset — not sending", file=sys.stderr)
        return False
    body = json.dumps({"text": msg, "parse_mode": "html"}).encode()
    try:
        req = urllib.request.Request(WEBHOOK, data=body, headers={
            "Content-Type": "application/json", "X-Secret": SECRET})
        with urllib.request.urlopen(req, timeout=30) as r:
            ok = r.status == 200
            if not ok:
                print(f"[warn] deliver/message HTTP {r.status}", file=sys.stderr)
            return ok
    except Exception as e:                                     # noqa: BLE001
        print(f"[warn] send via Zara failed: {e}", file=sys.stderr)
        return False


def main() -> int:
    quiet = "--quiet" in sys.argv
    reset = "--reset" in sys.argv
    st = {} if reset else load_state()
    seen = set(st.get("seen", []))
    prev_errsig = st.get("errsig", "")
    first_run = not seen

    hits: list[tuple[str, str, str]] = []
    errors: list[str] = []
    counts: dict[str, int] = {}

    for name, fn in SOURCES.items():
        try:
            rows, note = fn()
        except Exception as e:                                 # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {e}")
            continue
        if note:
            errors.append(f"{name}: {note}")
        counts[name] = len(rows)
        # One recruitment shows up several times -- advertisement, information
        # handout, corrigendum, user manual -- each with its own careerId.
        # Collapse them so a single opening pages once, not five times.
        fold: dict[str, tuple[str, str, str]] = {}
        for text, url in rows:
            if not AI_PAT.search(text):
                continue
            norm = re.sub(r"[^a-z0-9]+", " ",
                          re.sub(r"^(information handout|advance intimation|"
                                 r"corrigendum|user manual)\s*[-:]?\s*", "",
                                 text, flags=re.I).lower()).strip()[:70]
            fold.setdefault(norm, (name, text, url))
        for norm, (n, text, url) in fold.items():
            k = key(n, norm, "")     # key on the folded title, not the doc URL
            if k in seen:
                continue
            seen.add(k)
            hits.append((n, text, url))

    errsig = hashlib.sha1("|".join(sorted(errors)).encode()).hexdigest()[:12]
    save_state(seen, errsig)

    print(f"scanned: " + ", ".join(f"{k}={v} rows" for k, v in counts.items()))
    for e in errors:
        print(f"[SOURCE FAILED] {e}")
    print(f"new AI-matching: {len(hits)}")
    for n, t, u in hits:
        print(f"  [{n}] {t[:100]}\n        {u}")

    # First run seeds state silently, or every existing listing would page him.
    if first_run and not reset:
        print("(first run — state seeded, no alert sent)")
        hits = []

    if hits and not quiet:
        head = ("babu, ek AI job mila 👀" if len(hits) == 1
                else f"babu, {len(hits)} AI jobs mile 👀")
        lines = [head]
        for n, t, u in hits[:8]:
            lines.append(f"\n<b>{n}</b>\n{t[:220]}\n{u}")
        lines.append("\n\napply tu kar lena — main sirf bata rahi hoon.")
        notify("\n".join(lines))

    # A source that broke is worth paging about -- silence from a dead
    # scraper is indistinguishable from "no jobs". But only when the failure
    # CHANGES: UIDAI's portal has no DNS and would otherwise page twice a day
    # forever until it is muted, which is how alerts get ignored.
    if errors and not quiet and errsig != prev_errsig:
        notify("babu, careers watch mein ek source toot gaya:\n" + "\n".join(
            f"• {e[:200]}" for e in errors) +
            "\n\n<i>(ye tabhi aata hai jab error badalta hai)</i>")
    elif errors:
        print("(source failure unchanged since last run — no alert)")

    # Exit code mirrors the ALERT rule above, deliberately.
    #
    # `return 1 if errors else 0` meant one permanently-dead source left the
    # systemd unit permanently `failed`. That is the same alert-fatigue the
    # errsig check above exists to prevent, one layer down: a unit that is
    # always red is a unit nobody looks at, and it would have hidden SEBI
    # breaking too. UIDAI has been failing on every run since it was written.
    #
    # Red when the failure is NEW (something just broke) or when EVERY source
    # is down (the watch is blind, not merely degraded). A known, unchanged,
    # partial failure is reported in stdout and stays green.
    all_down = bool(errors) and len(errors) >= len(SOURCES)
    changed = bool(errors) and errsig != prev_errsig
    if all_down:
        print("[FATAL] every source failed — the watch is blind")
    return 1 if (all_down or changed) else 0


if __name__ == "__main__":
    sys.exit(main())
