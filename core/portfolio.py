"""core/portfolio.py — silent analytics for Owner's portfolio channel.

The portfolio site (example.com / .co.in) posts a message to a private
Telegram channel on every visit and every contact-form inquiry. Zara
captures each one SILENTLY (no ping to Owner), parses it, and accumulates
analytics — chiefly WHERE the site is viewed from — into a small sqlite
db. A graph + report are available on demand and as a weekly digest to
the ops bot.

Message formats (from the live channel):

  🔔 Portfolio Visit #N
  📍 Silchar, IN
  💻 Linux aarch64
  📱 420x934
  🕐 6/11/2026, 11:11:16 PM
  📊 Total Views: 1 (1 by this visitor)

  📩 New portfolio inquiry
  From: hi <visitor@example.com>
  Message:
  hi

Pure stdlib + PIL (for the bar chart). No LLM, no network beyond the
graph delivery. Never raises into the Telethon handler.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DB_PATH = Path.home() / ".agent_data" / "portfolio.db"
_GRAPH_DIR = Path.home() / ".agent_data" / "portfolio"


# ── parsing ─────────────────────────────────────────────────────────


def _line_after(text: str, marker: str) -> str:
    """Return the remainder of the first line containing `marker`,
    stripped of the marker and surrounding space/emoji."""
    for line in text.splitlines():
        if marker in line:
            return line.split(marker, 1)[1].strip(" :\t").strip()
    return ""


def _split_location(loc: str) -> tuple[str, str]:
    """'Silchar, IN' -> ('Silchar', 'IN'). Country-only -> ('', cc)."""
    loc = loc.strip()
    if not loc:
        return "", ""
    if "," in loc:
        city, country = loc.rsplit(",", 1)
        return city.strip(), country.strip()
    return "", loc.strip()


def parse_message(text: str) -> Optional[dict]:
    """Parse one channel message into a structured event, or None if it
    isn't a visit/inquiry we track (e.g. a bare running-total update)."""
    if not text:
        return None
    low = text.lower()

    if "portfolio inquiry" in low:
        m = re.search(r"From:\s*(.*?)\s*<([^>]+)>", text, re.I)
        name = m.group(1).strip() if m else ""
        email = m.group(2).strip() if m else ""
        msg = ""
        mm = re.search(r"Message:\s*(.+)", text, re.I | re.S)
        if mm:
            msg = mm.group(1).strip()
        return {"kind": "inquiry", "name": name, "email": email, "message": msg}

    if "portfolio visit" in low:
        loc = _line_after(text, "📍")
        if not loc:
            # fallback: a 'City, CC' line (2-letter country)
            for line in text.splitlines():
                if re.match(r"^[^\d].*,\s*[A-Z]{2}\s*$", line.strip()):
                    loc = re.sub(r"^[^\w]*", "", line.strip())
                    break
        city, country = _split_location(loc)
        platform = _line_after(text, "💻")
        resolution = _line_after(text, "📱")
        if not resolution:
            r = re.search(r"\b(\d{3,4}x\d{3,4})\b", text)
            resolution = r.group(1) if r else ""
        raw_ts = _line_after(text, "🕐")
        total = visitor = 0
        tv = re.search(r"Total Views:\s*(\d+)\s*\((\d+)\s*by this visitor\)", text, re.I)
        if tv:
            total, visitor = int(tv.group(1)), int(tv.group(2))
        return {
            "kind": "visit", "city": city, "country": country,
            "platform": platform, "resolution": resolution,
            "raw_ts": raw_ts, "total_views": total, "visitor_views": visitor,
        }

    return None


# ── store ───────────────────────────────────────────────────────────


class PortfolioStore:
    def __init__(self, db_path: Path | str = _DB_PATH) -> None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(p), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS visits (
                    tg_id INTEGER UNIQUE, ts REAL,
                    city TEXT, country TEXT, platform TEXT,
                    resolution TEXT, raw_ts TEXT, total_views INTEGER
                )""")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS inquiries (
                    tg_id INTEGER UNIQUE, ts REAL,
                    name TEXT, email TEXT, message TEXT
                )""")
            self._conn.commit()

    def record_message(self, text: str, tg_id: Optional[int] = None) -> Optional[str]:
        """Parse + store one message. Returns the kind ('visit'/'inquiry')
        or None. INSERT OR IGNORE on tg_id makes re-processing idempotent."""
        d = parse_message(text)
        if not d:
            return None
        try:
            with self._lock:
                if d["kind"] == "visit":
                    self._conn.execute(
                        "INSERT OR IGNORE INTO visits (tg_id, ts, city, country, "
                        "platform, resolution, raw_ts, total_views) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (tg_id, time.time(), d["city"], d["country"],
                         d["platform"], d["resolution"], d["raw_ts"],
                         d["total_views"]))
                else:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO inquiries (tg_id, ts, name, "
                        "email, message) VALUES (?,?,?,?,?)",
                        (tg_id, time.time(), d["name"], d["email"], d["message"]))
                self._conn.commit()
            return d["kind"]
        except Exception as e:  # noqa: BLE001
            logger.warning("portfolio record failed: %s", e)
            return None

    def _top(self, column: str, limit: int = 12) -> list[tuple[str, int]]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {column}, COUNT(*) c FROM visits "
                f"WHERE {column} != '' GROUP BY {column} ORDER BY c DESC LIMIT ?",
                (limit,)).fetchall()
        return [(r[0], r[1]) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            total_visits = self._conn.execute(
                "SELECT COUNT(*) FROM visits").fetchone()[0]
            total_inq = self._conn.execute(
                "SELECT COUNT(*) FROM inquiries").fetchone()[0]
        return {
            "total_visits": total_visits,
            "total_inquiries": total_inq,
            "by_city": self._top("city"),
            "by_country": self._top("country"),
            "by_platform": self._top("platform"),
        }

    def recent_inquiries(self, limit: int = 5) -> list[tuple[str, str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, email, message FROM inquiries "
                "ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]


# ── report + graph ──────────────────────────────────────────────────


def report_text(store: PortfolioStore) -> str:
    s = store.stats()
    if s["total_visits"] == 0 and s["total_inquiries"] == 0:
        return "📊 Portfolio analytics: no data captured yet."
    lines = [
        "📊 **Portfolio Analytics**",
        f"Total visits: {s['total_visits']}  •  inquiries: {s['total_inquiries']}",
    ]
    if s["by_city"]:
        lines.append("\nTop locations:")
        for city, n in s["by_city"][:8]:
            lines.append(f"  • {city}: {n}")
    if s["by_country"]:
        lines.append("\nBy country: " + ", ".join(
            f"{c} ({n})" for c, n in s["by_country"][:6]))
    if s["by_platform"]:
        lines.append("By platform: " + ", ".join(
            f"{p} ({n})" for p, n in s["by_platform"][:5]))
    return "\n".join(lines)


def render_graph(store: PortfolioStore, out_path: Optional[Path] = None,
                 by: str = "city") -> Optional[str]:
    """Render a horizontal bar chart of top locations to PNG via PIL.
    Returns the file path, or None if PIL is unavailable / no data."""
    s = store.stats()
    data = s["by_city"] if by == "city" else s["by_country"]
    data = [(k, v) for k, v in data if k][:12]
    if not data:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # noqa: BLE001
        return None

    W, row_h, pad, label_w = 820, 38, 24, 200
    H = pad * 2 + 50 + row_h * len(data)
    img = Image.new("RGB", (W, H), (18, 20, 28))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(16)
        title_font = ImageFont.load_default(22)
    except Exception:  # older PIL
        font = ImageFont.load_default()
        title_font = font

    d.text((pad, pad), f"Portfolio views by {by}", fill=(235, 235, 245),
           font=title_font)
    mx = max(v for _, v in data) or 1
    bar_area = W - label_w - pad * 2 - 60
    y = pad + 50
    for name, val in data:
        label = (name[:22]) if name else "?"
        d.text((pad, y + row_h // 2 - 9), label, fill=(200, 205, 220), font=font)
        bar_w = int(bar_area * (val / mx))
        d.rectangle([label_w, y + 6, label_w + bar_w, y + row_h - 8],
                    fill=(90, 140, 245))
        d.text((label_w + bar_w + 10, y + row_h // 2 - 9), str(val),
               fill=(235, 235, 245), font=font)
        y += row_h

    _GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(out_path) if out_path else (_GRAPH_DIR / "views_by_location.png")
    img.save(out)
    return str(out)


# ── module singleton ────────────────────────────────────────────────

_store: Optional[PortfolioStore] = None
_store_lock = threading.Lock()


def get_store() -> PortfolioStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = PortfolioStore()
    return _store


async def backfill(client, channel_id: int, limit: int = 800) -> int:
    """One-time history scan so the graph isn't empty on first run.
    Iterates the channel's recent messages and records each. Returns the
    number of new rows. Safe to call repeatedly (INSERT OR IGNORE)."""
    store = get_store()
    n = 0
    try:
        async for msg in client.iter_messages(channel_id, limit=limit):
            txt = getattr(msg, "raw_text", None) or getattr(msg, "message", "") or ""
            if store.record_message(txt, tg_id=msg.id):
                n += 1
    except Exception as e:  # noqa: BLE001
        logger.warning("portfolio backfill failed: %s", e)
    logger.info("portfolio backfill: recorded %d messages", n)
    return n
