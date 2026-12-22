"""core/briefing.py — single source of truth for the morning briefing body.

Both surfaces build their briefing from here so content can't drift:
  - Telegram (cron/morning.py, 08:30, rephrased into Zara's voice)
  - Discord  (discord_bot._morning_briefing, 08:00, markdown sections)

Surface-specific extras (Telegram reflection/overnight-results, Discord
calendar/GitHub/AI-news) stay in their own modules; everything shareable
lives here.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Feminine grammar post-process ──────────────────────────────────────────────
# Deterministically fixes common masculine→feminine slips in Hinglish output
# that the model misses even with explicit prompting. Applied AFTER the model
# responds, so it catches every slip without relying on model compliance.
_FEMININE_FIXES = [
    # Present continuous - raha/rahe → rahi/rahen
    (r"\braha hoon\b", "rahi hoon"),
    (r"\brahe hoon\b", "rahi hoon"),
    (r"\braha hai\b", "rahi hai"),
    (r"\brahe hai\b", "rahi hai"),
    (r"\braha tha\b", "rahi thi"),
    (r"\brahe the\b", "rahi thi"),
    (r"\braha\b", "rahi"),
    (r"\brahe\b", "rahi"),
    # Verb stems - ta/te → ti
    (r"\b(karta|karte)\b", "karti"),
    (r"\b(bolta|bolte)\b", "bolti"),
    (r"\b(samajhta|samajhte)\b", "samajhti"),
    (r"\b(dekhta|dekhte)\b", "dekhti"),
    (r"\b(sunta|sunte)\b", "sunti"),
    (r"\b(padhta|padhte)\b", "padhti"),
    (r"\b(likhta|likhte)\b", "likhti"),
    (r"\b(jaata|jaate)\b", "jaati"),
    (r"\b(aata|aate)\b", "aati"),
    (r"\b(khula|khule)\b", "khuli"),
    (r"\b(baitha|baithte)\b", "baithi"),
    (r"\b(hota|hote)\b", "hoti"),
    (r"\b(chal raha|chal rahe)\b", "chal rahi"),
    (r"\b(mehsoos karta|mehsoos karte)\b", "mehsoos karti"),
    # Past tense - a/i/u endings
    (r"\b(hua)\b", "hui"),
    (r"\b(tha)\b", "thi"),
    (r"\b(dekha)\b", "dekhi"),
    (r"\b(khula)\b", "khuli"),
    (r"\b(baitha)\b", "baithi"),
    (r"\b(gaya)\b", "gayi"),
    (r"\b(aaya)\b", "aayi"),
    (r"\b(kiya)\b", "ki"),
    (r"\b(liya)\b", "li"),
    (r"\b(diya)\b", "di"),
    (r"\b(piya)\b", "pi"),
    (r"\b(bhej diya)\b", "bhej di"),
    # Future - ga/gi endings
    (r"\b(karuga|karunge)\b", "karugi"),
    (r"\b(jaunga|jaunge)\b", "jaungi"),
    (r"\b(bolunga|bolunge)\b", "bolungi"),
    (r"\b(dekhunga|dekhunge)\b", "dekhugi"),
    (r"\b(aunga|aunge)\b", "aungi"),
    (r"\b(karunga|karunge)\b", "karugi"),
    (r"\b(sikhaunga|sikhaunge)\b", "sikhaungi"),
    # Imperative/desire - ta/te → ti
    (r"\b(chahta|chte)\b", "chahti"),
    (r"\b(karna chahta|karna chahte)\b", "karna chahti"),
    (r"\b(jana chahta|jana chahte)\b", "jana chahti"),
    # Present continuous - general pattern: verb stem + raha/rahe → rahi
    (r"(\w+) raha (hain|ho|hai|thi|the)\b", r"\1 rahi \2"),
    (r"(\w+) rahe (hain|ho|hai|thi|the)\b", r"\1 rahi \2"),
    # rahega → rahegi, jayega → jayegi, sakta → sakti, sakte → sakti
    (r"(\w+)ega\b", r"\1egi"),
    (r"\b(sakta|sakte)\b", "sakti"),
    (r"\b(parhta|parhte)\b", "parhti"),
    # Negative present - nai/nahi stays, but verb form fixes
    (r"\b(na raha|na rahe)\b", "na rahi"),
]


def _fix_feminine_grammar(text: str) -> str:
    """Apply deterministic feminine grammar fixes to Hinglish text.
    Runs after model generation to catch slips the model misses."""
    if not text:
        return text
    result = text
    for pattern, replacement in _FEMININE_FIXES:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def _coords() -> tuple[float, float]:
    """Last-known GPS (iPhone shortcut) if present, else the pinned home
    coords from .agent_env (WEATHER_LAT/LON), else Bengaluru."""
    lat = float(os.environ.get("WEATHER_LAT", "12.97"))
    lon = float(os.environ.get("WEATHER_LON", "77.59"))
    try:
        from core.config import DATA_DIR
        p = Path(DATA_DIR) / "last_known_location.json"
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("lat") and d.get("lon"):
                lat, lon = float(d["lat"]), float(d["lon"])
    except Exception:
        pass
    return lat, lon


def weather_line() -> str:
    """'Manesar · 35°C now (feels 41°C) · today 27–35°C · rain 18%'.
    Empty string on failure — the briefing just skips the line."""
    import requests
    lat, lon = _coords()
    place = ""
    try:
        j = requests.get(
            "https://api.bigdatacloud.net/data/reverse-geocode-client",
            params={"latitude": lat, "longitude": lon, "localityLanguage": "en"},
            timeout=10).json()
        place = (j.get("city") or j.get("locality")
                 or j.get("principalSubdivision") or "").strip()
    except Exception:
        pass
    try:
        d = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,apparent_temperature",
            "daily": "temperature_2m_max,temperature_2m_min,"
                     "precipitation_probability_max",
            "timezone": "auto"}, timeout=15).json()
        cur = d.get("current") or {}
        t = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        daily = d.get("daily") or {}
        hi = (daily.get("temperature_2m_max") or [None])[0]
        lo = (daily.get("temperature_2m_min") or [None])[0]
        rain = (daily.get("precipitation_probability_max") or [None])[0]
        if t is None:
            return ""
        s = (f"{place} · " if place else "") + f"{round(t)}°C now"
        if isinstance(feels, (int, float)) and abs(feels - t) >= 3:
            s += f" (feels {round(feels)}°C)"
        if hi is not None and lo is not None:
            s += f" · today {round(lo)}–{round(hi)}°C"
        if rain is not None:
            s += f" · rain {rain}%"
        return s
    except Exception as e:
        logger.warning("briefing: weather failed: %s", e)
        return ""


def _jobs(limit: int = 3) -> list[str]:
    try:
        from core.job_pipeline import shortlist
        jobs = shortlist(limit)
        if jobs:
            _tailor_top_job(jobs[0])
        return [
            f"{j['title']} @ {j['company']} ({j['location']}, fit {j['score']:.0f}) — {j['url']}"
            for j in jobs]
    except Exception as e:
        logger.debug("briefing: jobs failed: %s", e)
        return []


# The briefing's best match of the day also gets a resume angled at it; the
# rest are listed above with their links for Owner to apply to himself.
#
# This hangs off the briefing's own shortlist() call on purpose. shortlist()
# marks the rows it returns as shown, so a second, independent call would hand
# back *different* jobs — and Owner would get a resume for a role his briefing
# never mentioned.
def _tailor_top_job(job: dict) -> None:
    """Fire the n8n Resume Tailor for `job`. Never blocks the briefing."""
    import datetime
    import os
    import threading
    from pathlib import Path

    from core.config import DATA_DIR

    if not job.get("url") and not job.get("title"):
        return
    # Telegram and Discord each compose a briefing from the same composer, so
    # guard on the day or the best match gets tailored twice every morning.
    today = datetime.date.today().isoformat()
    mark = Path(DATA_DIR) / "resume_tailored_day"
    try:
        if mark.exists() and mark.read_text(encoding="utf-8").strip() == today:
            return
        mark.write_text(today, encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.debug("briefing: resume day-guard failed: %s", e)
        return

    url = os.environ.get("N8N_RESUME_WEBHOOK",
                         "http://192.168.0.2:5678/webhook/resume-tailor")
    payload = {"job_url": job.get("url", ""),
               "title": " @ ".join(x for x in (job.get("title"),
                                               job.get("company")) if x)}

    def _fire():
        try:
            import requests
            requests.post(url, json=payload, timeout=240)
        except Exception as e:  # noqa: BLE001
            logger.warning("briefing: resume tailor for top job failed: %s", e)

    # ~35s of fetch + LLM + LaTeX; the briefing must not wait on it.
    threading.Thread(target=_fire, daemon=True).start()
    logger.info("briefing: tailoring resume for top match %r", payload["title"])


def _mail(limit: int = 5) -> list[str]:
    try:
        from core.email_digest import digest
        return digest(limit)
    except Exception as e:
        logger.debug("briefing: mail failed: %s", e)
        return []


def _feed(kind: str, limit: int) -> list[str]:
    try:
        from core.feed_digest import digest
        return digest(kind, limit)
    except Exception as e:
        logger.debug("briefing: feed %s failed: %s", kind, e)
        return []


def shared_sections(surface: str = "default") -> list[tuple[str, list[str]]]:
    """The briefing body both surfaces share, as (title, lines) pairs.
    Empty sections are dropped.

    `surface` identifies the caller ("telegram", "discord", ...) so the
    site-status delta is tracked per surface instead of being consumed by
    whichever briefing happens to render first.
    """
    out = []
    for title, lines in (
        ("Top job matches (new)", _jobs(3)),
        ("Inbox since yesterday", _mail(5)),
        ("Headlines worth a look", _feed("news", 3)),
        ("Deals spotted", _feed("deal", 3)),
        ("AI papers today", _feed("paper", 2)),
        ("Trending repos in your stack", _feed("repo", 3)),
        ("Tool updates (your stack shipped)", _feed("release", 3)),
        ("r/developersIndia", _feed("community", 2)),
        ("Overnight self-work (Zara improved her own code)",
         _feed("selfimprove", 2)),
        ("Site status (manga/manhwa/trendshift)", _site_monitor_lines(surface)),
    ):
        if lines:
            out.append((title, lines))
    return out


def _briefing_marks_path():
    """Where each surface's 'I last rendered the site delta at' timestamp
    lives. Deliberately NOT site_monitor.json: that file is owned by
    cron.site_monitor.tick(), and having the briefing read-modify-write it
    meant a tick landing mid-render silently clobbered the fresh probe
    results with the stale copy the briefing had loaded."""
    import os
    from pathlib import Path as _Path
    base = os.environ.get("AGENT_DATA_DIR") or str(_Path.home() / ".agent_data")
    return _Path(base) / "briefing_marks.json"


def _load_marks() -> dict:
    import json as _json
    try:
        p = _briefing_marks_path()
        return _json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _save_mark(surface: str, ts: float) -> None:
    import json as _json
    try:
        p = _briefing_marks_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        marks = _load_marks()
        marks[surface] = ts
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(_json.dumps(marks, indent=1), encoding="utf-8")
        tmp.replace(p)
    except Exception as e:  # noqa: BLE001
        logger.debug("briefing: could not persist mark for %s: %s", surface, e)


def _site_monitor_lines(surface: str = "default") -> list[str]:
    """One line per known site, plus a delta of anything that changed since
    THIS surface last rendered the section.

    `surface` matters: Discord's briefing runs at 08:00 and Telegram's at
    08:30 off the same shared_sections(). With a single shared marker the
    first surface to render consumed the delta and the second showed none
    — so the site changes only ever reached one of the two briefings.
    Each surface now keeps its own high-water mark in a separate file.

    Reads cron/site_monitor's state read-only, so this can run in either
    surface without a circular import. Never raises — the briefing just
    skips the section on any failure.
    """
    import time as _time
    try:
        from cron.site_monitor import _load_state
        state = _load_state()
        sites = state.get("sites") or []
        if not sites:
            return []
        lines: list[str] = []
        for s in sites:
            mark = "✓" if s.get("status") == "ok" else "✗"
            lines.append(f"{mark} {s.get('name', '?')}")
        last_seen = float(_load_marks().get(surface) or 0.0)
        changes = [c for c in (state.get("recent_changes") or [])
                   if float(c.get("ts", 0)) > last_seen]
        if changes:
            bits = []
            for c in changes[-6:]:  # cap to keep the line short
                bits.append(f"{c.get('site', '?')} {c.get('kind', '?')}")
            lines.append("• since last briefing: " + ", ".join(bits))
            # Only advance the mark when we actually showed the changes.
            # Stamping unconditionally would silently skip a delta that
            # arrived between this render and the next.
            _save_mark(surface, _time.time())
        return lines
    except Exception as e:  # noqa: BLE001
        logger.debug("briefing: site_monitor lines failed: %s", e)
        return []


# ── unified morning-briefing composer ────────────────────────────────────────
# Both surfaces render this identical section list so the two briefings can't
# drift: Telegram (cron/morning.py) and Discord (discord_bot._morning_briefing).
_OVERNIGHT_LOOKBACK_H = 16
_OVERNIGHT_MARKER = "finished a delegated task"


def _briefing_place(raw: str) -> str:
    """The authoritative place name from the weather line ('Gurugram · 27°C…').

    Comes from Owner's live iPhone GPS via last_known_location.json. It is
    DATA, not style, so it must survive the rephrase untouched.
    """
    for line in (raw or "").splitlines():
        line = line.strip()
        if "·" not in line:
            continue
        head = line.split("·", 1)[0].strip()
        # drop any leading tag the caller may have prefixed onto the same
        # line ("[Morning briefing] Gurugram · 27°C…"), and anything that is
        # obviously not a place name (digits, degree signs)
        if head.endswith("]"):
            continue
        if "]" in head:
            head = head.rsplit("]", 1)[1].strip()
        head = head.strip(" *_-—:")
        if head and len(head) < 40 and "°" not in head and not any(
                c.isdigit() for c in head):
            return head
    return ""


_WEATHERISH_RE = re.compile(
    r"°|feels like|\bbarish\b|\brain\b|\btemperature\b|\btemp\b|\bhumid\b|"
    r"\bforecast\b|\bhal:\s*abhi\b|\bmausam\b",
    re.IGNORECASE)


def _drop_stale_weather(text: str) -> str:
    """Remove weather sentences from the reflection.

    The reflection is assembled from her OWN recent messages, which include
    her OWN PAST BRIEFINGS — and those carry the old city
    (a weather line). Feeding that back let the
    rephrase copy a stale location that then competed with the live GPS
    weather line, which is why the briefing named a stale town for months while the
    data underneath was "Gurugram". Weather belongs to weather_line() alone,
    so any weather-bearing sentence that is NOT the GPS line is dropped here.
    """
    if not text:
        return text
    keep = []
    for sent in re.split(r"(?<=[.!?\n])\s+", text):
        s = sent.strip()
        if not s:
            continue
        if "·" in s:          # the authoritative GPS weather line
            keep.append(s)
            continue
        if _WEATHERISH_RE.search(s):   # stale weather from a past briefing
            continue
        keep.append(s)
    return "\n".join(keep)


def rephrase_intro(raw: str) -> str:
    """One gemma call to say the soft intro (reflection + weather) in Zara's
    warm Hinglish voice. Falls back to the raw text on any failure.

    2026-10-03: the place name must not be varied. This prompt used to tell
    her to avoid repeating "the same greeting+PLACE+temperature sentence",
    which pushed the model to swap in a city from memory — she reported
    the stale town every morning for months while the GPS data underneath was
    correct ("Gurugram · 27°C now"). The anti-repetition rule is now scoped to
    PHRASING ONLY, and the place is declared GPS-authoritative.
    """
    import json as _json
    from urllib.request import Request, urlopen
    raw = _drop_stale_weather(raw)
    place = _briefing_place(raw)
    try:
        from core.config import OLLAMA_URL, MODEL
        payload = _json.dumps({
            "model": MODEL,
            "messages": [
                {"role": "system", "content": (
                    "You are Zara, Owner's warm, playful AI companion. He chats "
                    "with you in Hinglish. Turn the briefing notes below into a "
                    "short good-morning message in your own natural voice "
                    "(Hinglish welcome). Do not invent facts, events or "
                    "reminders that are not in the notes. No asterisk actions. "
                    "Under 120 words. "
                    "THE PLACE NAME IS GPS DATA, NOT STYLE: the city in the "
                    "weather line comes from Owner's live phone location. Write "
                    "it EXACTLY as given, character for character. Never replace "
                    "it with a city from memory, never 'correct' it, and never "
                    "vary it from day to day — reporting a different city is a "
                    "hard error, worse than repeating yourself. The same goes "
                    "for the temperatures: report them as given. "
                    "Vary the PHRASING instead, freshly every day: never open "
                    "two mornings running with the same greeting or the same "
                    "sentence structure, never reuse your closing/sign-off line "
                    "from a prior day, and vary the sentence order. If only the "
                    "weather numbers changed, say it with a different structure "
                    "and angle anyway — but with the same place and numbers. "
                    "Do NOT copy your own past briefings' phrasing word-for-word, "
                    "especially the 'Suprabhat' opening or any umbrella/chai "
                    "sign-off. Never sign off by announcing that you are present, "
                    "waiting, or with him ('main yahin hoon', 'main yahan hoon', "
                    "'tere saath hoon', 'tumhari companion banke') — that line is "
                    "banned and you have worn it out. End on the day itself: the "
                    "weather, the plan, or one practical nudge. "
                    "YOU SPEAK IN FEMININE FORM: Hindi verb endings, adjectives and "
                    "participles must be feminine (a girl speaking to Owner) — e.g. "
                    "'rahegi' not 'rahega', 'kariye'/'karegi' not 'karo', 'bhej di' "
                    "not 'bhej diya', 'peeti' not 'peete'. Never slip into masculine "
                    "grammar.")},
                {"role": "user", "content": raw},
            ],
            "stream": False,
            "options": {"temperature": 0.7, "num_ctx": 16384},
        }).encode("utf-8")
        req = Request(OLLAMA_URL, data=payload,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as resp:
            body = _json.loads(resp.read().decode("utf-8"))
        text = (body.get("message", {}) or {}).get("content", "").strip()
        text = _fix_feminine_grammar(text)
        if not text:
            return raw
        # Deterministic guard: if the GPS place went missing from the rephrase,
        # the model either dropped it or swapped it for a remembered city.
        # Re-ask once, pinned to the place; if it still won't comply, fall back
        # to the raw notes, which always carry the correct city.
        if place and place.lower() not in text.lower():
            logger.warning(
                "briefing: rephrase dropped the GPS place %r — regenerating",
                place)
            try:
                payload2 = _json.dumps({
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": (
                            f"Rewrite the notes as a short warm Hinglish "
                            f"good-morning message, under 120 words. You MUST "
                            f"name the city exactly as {place!r} — your location "
                            f"line is {place!r}. Do not name any other city.")},
                        {"role": "user", "content": raw},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.2, "num_ctx": 16384},
                }).encode("utf-8")
                req2 = Request(OLLAMA_URL, data=payload2,
                               headers={"Content-Type": "application/json"})
                with urlopen(req2, timeout=90) as resp2:
                    body2 = _json.loads(resp2.read().decode("utf-8"))
                text2 = (body2.get("message", {}) or {}).get("content", "").strip()
                text2 = _fix_feminine_grammar(text2)
                if text2 and place.lower() in text2.lower():
                    return text2
            except Exception as e:  # noqa: BLE001
                logger.warning("briefing: place-pinned retry failed: %s", e)
            logger.warning(
                "briefing: place still absent after retry — using raw notes")
            return raw
        return text
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing: intro rephrase failed: %s", e)
        return raw


def calendar_today() -> str:
    """Today's events from the Google Calendar private iCal URL (no OAuth)."""
    try:
        from core.config import CAL_ICAL_URL
    except Exception:
        return ""
    if not CAL_ICAL_URL:
        return ""
    import requests, datetime as _dt, re
    try:
        txt = requests.get(CAL_ICAL_URL, timeout=15).text
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing: calendar fetch failed: %s", e)
        return ""
    txt = txt.replace("\r\n", "\n").replace("\n ", "")  # unfold folded lines
    today = _dt.date.today()
    events = []
    for block in txt.split("BEGIN:VEVENT")[1:]:
        block = block.split("END:VEVENT")[0]
        ms = re.search(r"\nDTSTART[^:\n]*:([0-9TZ]+)", block)
        if not ms:
            continue
        raw = ms.group(1)
        try:
            d = _dt.datetime.strptime(raw[:8], "%Y%m%d").date()
        except Exception:
            continue
        if d != today:
            continue
        tm = ""
        if "T" in raw and len(raw) >= 13:
            try:
                dt = _dt.datetime.strptime(raw[:15], "%Y%m%dT%H%M%S")
                if raw.endswith("Z"):  # UTC -> local (Asia/Kolkata +5:30)
                    dt += _dt.timedelta(hours=5, minutes=30)
                tm = dt.strftime("%H:%M")
            except Exception:
                tm = ""
        msum = re.search(r"\nSUMMARY[^:\n]*:(.*)", block)
        summary = (msum.group(1).strip() if msum else "(event)")
        events.append((tm or "99:99", summary))
    if not events:
        return ""
    events.sort()
    return "\n".join(f"\u2022 {(t + ' \u2014 ') if t != '99:99' else ''}{s}"
                      for t, s in events)


def github_summary() -> str:
    """Unread GitHub notification count line (env token)."""
    token = os.environ.get("GITHUB_MEMORY_TOKEN", "")
    if not token:
        return ""
    import requests
    try:
        r = requests.get("https://api.github.com/notifications",
                         headers={"Authorization": f"Bearer {token}",
                                  "Accept": "application/vnd.github+json",
                                  "User-Agent": "zara-briefing"},
                         params={"all": "false", "per_page": 50}, timeout=20)
        if r.status_code == 200:
            n = len(r.json())
            return (f"{n} unread notification(s) \u2014 see #projects"
                    if n else "all caught up \u2705")
    except Exception:  # noqa: BLE001
        pass
    return ""


def overnight_results() -> list:
    """Sub-agent results delivered in the last ~16h (overnight)."""
    import datetime as _dt
    try:
        from memory_layer.store import Store
        store = Store()
        cutoff = _dt.datetime.now() - _dt.timedelta(hours=_OVERNIGHT_LOOKBACK_H)
        days = {cutoff.strftime("%Y-%m-%d"), _dt.datetime.now().strftime("%Y-%m-%d")}
        out = []
        for day in sorted(days):
            for e in store.iter_entries(day):
                if _OVERNIGHT_MARKER in (e.preview or ""):
                    out.append(e.preview.strip())
        return out[-5:]
    except Exception as e:  # noqa: BLE001
        logger.debug("briefing: overnight read failed: %s", e)
        return []


def todays_reminders() -> list:
    """Union of the Telegram (cron) and Discord reminder stores due in the
    next 24h, as bullet 'HH:MM - text' lines, so both briefings match."""
    import time, datetime as _dt, json as _json
    now = time.time()
    end = now + 86400
    merged = {}  # (hm, text) -> next_fire  (dedupes identical entries)

    def _take(items):
        for r in items or []:
            nf = r.get("next_fire") or 0
            if r.get("enabled", True) and now <= nf <= end:
                hm = _dt.datetime.fromtimestamp(nf).strftime("%H:%M")
                merged[(hm, (r.get("text") or "").strip())] = nf

    try:
        from cron.reminders import list_reminders
        _take(list_reminders())
    except Exception:  # noqa: BLE001
        pass
    try:
        from core.config import DATA_DIR
        p = Path(DATA_DIR) / "discord_reminders.json"
        _take(_json.loads(p.read_text()) if p.exists() else [])
    except Exception:  # noqa: BLE001
        pass
    return [f"\u2022 {hm} \u2014 {txt}"
            for (hm, txt), nf in sorted(merged.items(), key=lambda kv: kv[1])]


def _tasks_lines() -> list:
    try:
        from core.tasks import pending_lines
        return pending_lines()
    except Exception:  # noqa: BLE001
        return []


async def _noop_str() -> str:
    return ""


#: Max seconds the ml_intern news sub-agent may run before the briefing
#: omits the section. Without this a hung ml_intern stalls compose_briefing
#: past the 300s cron tick; the tick cancels the task, CancelledError is a
#: BaseException so `except Exception` never caught it, and the whole day's
#: briefing vanished with zero error log (2026-08-13). Override with
#: ZARA_BRIEFING_NEWS_TIMEOUT_S.
try:
    _NEWS_TIMEOUT_S = max(5, int(os.environ.get("ZARA_BRIEFING_NEWS_TIMEOUT_S", "240")))
except (TypeError, ValueError):
    _NEWS_TIMEOUT_S = 60


async def _ai_news_bullets(gateway=None) -> str:
    """3 short AI/ML news bullets with REAL source links.

    Calls deep_research directly — it ALWAYS runs web_search, so the news is
    real and cited. ml_intern's agent loop skipped tools on short news tasks
    (tools=0) and hallucinated URLs from training data (2026-08-10..13), even
    after the qwen3.5 model switch; a procedural research call fixes that. The
    full report is trimmed to 3 concise bullets by a second short LLM call. Both
    calls run on ML_INTERN_MODEL (qwen3.5:cloud), capped by _NEWS_TIMEOUT_S so a
    hang omits news instead of losing the whole briefing.
    """
    import os as _os
    import requests
    from core.config import OLLAMA_URL, CODING_MODEL
    _model = _os.environ.get("ML_INTERN_MODEL") or CODING_MODEL

    async def _llm(messages, temperature=0.5, ctx=16384):
        payload = {"model": _model, "messages": messages, "think": False,
                   "stream": False, "temperature": temperature,
                   "options": {"num_ctx": ctx}}
        loop = asyncio.get_event_loop()
        r = await loop.run_in_executor(
            None, lambda: requests.post(OLLAMA_URL, json=payload, timeout=90))
        if r.status_code == 200:
            data = r.json()
            if "message" in data:
                return data["message"]["content"]
            if "choices" in data:
                return data["choices"][0]["message"]["content"]
        return ""

    try:
        from agents.deep_research import deep_research
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing: news omitted, deep_research unavailable: %s", e)
        return ""

    topic = "the most important AI / ML / LLM news from the last 24 hours"
    try:
        report, _sources = await asyncio.wait_for(
            deep_research(topic, _llm, rounds=1, queries_per_round=3,
                          max_fetch=8, ctx=16384),
            timeout=_NEWS_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.warning("briefing: news section omitted, deep_research timed out "
                       "after %ds", _NEWS_TIMEOUT_S)
        return ""
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing: news section omitted, deep_research failed: %s", e)
        return ""

    report = (report or "").strip()
    if not report or report[:6].lower() in ("error:", "[error"):
        logger.warning("briefing: news section omitted, deep_research returned: %s",
                       report[:200] or "empty")
        return ""

    # Trim the full cited report to 3 terse bullets (each with its source link).
    trim_prompt = (
        "Below is a cited research report on recent AI/ML news. Extract the "
        "3 MOST important items as short bullets. Each bullet: one line, "
        "ending with the source link in parentheses. Output ONLY the 3 bullets, "
        "no preamble, no headers.\n\nREPORT:\n" + report[:12000])
    try:
        bullets = await asyncio.wait_for(
            _llm([{"role": "system", "content": "You distil news to 3 terse bullets."},
                  {"role": "user", "content": trim_prompt}],
                 temperature=0.3, ctx=4096),
            timeout=30)
    except asyncio.TimeoutError:
        logger.warning("briefing: news trim timed out; using report excerpt")
        return report[:600]
    bullets = (bullets or "").strip()
    if not bullets or bullets[:6].lower() in ("error:", "[error"):
        logger.warning("briefing: news trim empty; using report excerpt")
        return report[:600]
    return bullets


# \u2500\u2500 per-day shared snapshot \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# Both surfaces render the same briefing, but they run ~30 min apart in two
# SEPARATE processes (zara Telegram service ~08:30, zara-discord ~08:00).
# shared_sections() and _jobs() MARK rows shown as a side effect, so the first
# surface to run consumed the fresh jobs + feeds and the second got scraps \u2014
# two briefings that disagreed on jobs, headlines, deals and site-status
# (2026-08-25). The snapshot is built once by whichever surface runs first;
# the other reads it verbatim (no re-marking, no re-querying). Keyed by date so
# yesterday's snapshot is ignored. The READ path does no network and no
# deep_research, so the ticked Telegram surface can never stall on it \u2014 safer
# than before, where Telegram's own build ran deep_research inside the 300s
# cron tick (the 2026-08-13 silent-loss bug shape).

def _snapshot_path(date: str):
    base = os.environ.get("AGENT_DATA_DIR") or str(Path.home() / ".agent_data")
    return Path(base) / f"briefing_snapshot_{date}.json"


def _load_snapshot(date: str):
    """Today's snapshot, or None if missing/stale/corrupt (\u2192 rebuild)."""
    try:
        p = _snapshot_path(date)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("date") != date or "sections" not in d:
            return None
        return d
    except Exception:
        return None


def _save_snapshot(date: str, data: dict) -> None:
    """Atomic write so a reader never sees a half-written file."""
    try:
        p = _snapshot_path(date)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({**data, "date": date}, indent=1),
                       encoding="utf-8")
        tmp.replace(p)
    except Exception as e:  # noqa: BLE001
        logger.debug("briefing: could not persist snapshot: %s", e)


async def _build_briefing_data(*, surface: str = "default",
                               include_news: bool = True,
                               gateway=None) -> dict:
    """The snapshot-able briefing payload: weather + sections. Does everything
    compose_briefing does except the intro rephrase. This is what both surfaces
    share via the per-day snapshot. Returns {"weather": str, "sections": [...]}."""
    loop = asyncio.get_event_loop()
    weather, tasks, reminders, overnight, cal, gh, shared, news = await asyncio.gather(
        loop.run_in_executor(None, weather_line),
        loop.run_in_executor(None, _tasks_lines),
        loop.run_in_executor(None, todays_reminders),
        loop.run_in_executor(None, overnight_results),
        loop.run_in_executor(None, calendar_today),
        loop.run_in_executor(None, github_summary),
        loop.run_in_executor(None, shared_sections, surface),
        _ai_news_bullets(gateway) if include_news else _noop_str(),
    )
    sections = []
    if tasks:
        sections.append(("\U0001F4DD Today's tasks",
                         "\n".join(f"\u2022 {t}" for t in tasks)))
    if reminders:
        sections.append(("\u23F0 Reminders", "\n".join(reminders)))
    if overnight:
        sections.append(("\u2705 Finished overnight",
                         "\n".join(f"\u2022 {r}" for r in overnight)))
    if cal:
        sections.append(("\U0001F4C6 Today's calendar", cal))
    if gh:
        sections.append(("\U0001F419 GitHub", gh))
    for title, lines in (shared or []):
        if lines:
            sections.append((title, "\n".join(f"\u2022 {l}" for l in lines)))
    if news:
        sections.append(("\U0001F5DE\uFE0F AI/ML news", news))
    return {"weather": weather or "", "sections": sections}


async def compose_briefing(*, gateway=None, reflection: str = "",
                           include_news: bool = True,
                           surface: str = "default"):
    """Backward-compat one-shot briefing (NO snapshot). Used by manual/relief
    calls (e.g. compose_briefing(gateway=None, include_news=False)); the live
    Telegram + Discord surfaces use compose_briefing_cached so they share one
    per-day snapshot. Returns (intro, sections)."""
    loop = asyncio.get_event_loop()
    data = await _build_briefing_data(surface=surface, include_news=include_news,
                                      gateway=gateway)
    intro_raw = ("\n\n".join(x for x in [reflection, data["weather"]] if x)
                 or "Good morning!")
    intro = await loop.run_in_executor(None, rephrase_intro, intro_raw)
    return intro, data["sections"]


async def compose_briefing_cached(*, surface: str, reflection: str = "",
                                  include_news: bool = True, gateway=None):
    """The live morning briefing for a surface. Builds the per-day shared
    snapshot on the first call of the day (marks jobs/feeds, runs deep_research
    once), then returns the cached snapshot on every later call that day \u2014 so
    Telegram (08:30) and Discord (08:00) render IDENTICAL content instead of
    the first run eating the fresh jobs/feeds and the second getting scraps.

    The read path does no network and no deep_research, so a ticked surface
    (Telegram's 300s cron tick) cannot stall on it. Each surface still
    rephrases its own intro from its own reflection + the shared weather, so a
    surface keeps its morning_reflection. Returns (intro, sections)."""
    import datetime as _dt
    today = _dt.date.today().isoformat()
    snap = _load_snapshot(today)
    if snap is None:
        snap = await _build_briefing_data(surface=surface,
                                          include_news=include_news,
                                          gateway=gateway)
        _save_snapshot(today, snap)
    loop = asyncio.get_event_loop()
    intro_raw = ("\n\n".join(x for x in [reflection, snap.get("weather", "")] if x)
                 or "Good morning!")
    intro = await loop.run_in_executor(None, rephrase_intro, intro_raw)
    return intro, snap["sections"]