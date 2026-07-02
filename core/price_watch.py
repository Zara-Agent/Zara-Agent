"""core/price_watch.py — price tracker for products Owner watches.

Items are added from chat ("zara, track this <url>") via the track_price
tool. The n8n Price Watch workflow hits /price/check every 6h; check_all()
re-fetches every active item, records the price, and pushes an alert when
something drops >=3% from the last recorded price. History accumulates in
DATA_DIR/price_watch.db for future "price kab girega" questions.

Extraction is generic-by-heuristic: JSON-LD offers.price first (most
reliable), then price meta tags, then visible ₹/Rs amounts. Sites with
aggressive bot-walls (Amazon sometimes) may fail — the tool says so
instead of storing garbage.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
DROP_ALERT_PCT = 3.0


def _db_path() -> Path:
    from core.config import DATA_DIR
    return Path(DATA_DIR) / "price_watch.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_db_path())
    c.executescript("""
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, url TEXT UNIQUE, currency TEXT DEFAULT 'INR',
            active INTEGER DEFAULT 1, created_ts REAL);
        CREATE TABLE IF NOT EXISTS prices (
            item_id INTEGER, ts REAL, price REAL);
    """)
    return c


def _fetch(url: str) -> str:
    req = Request(url, headers={
        "User-Agent": _UA, "Accept-Language": "en-IN,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml"})
    with urlopen(req, timeout=20) as r:
        return r.read(2_000_000).decode("utf-8", errors="replace")


def _extract_price(html: str) -> tuple[float | None, str]:
    """Return (price, currency). Tries JSON-LD, then meta tags, then
    visible rupee amounts."""
    # 1. JSON-LD offers
    for m in re.finditer(
            r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>',
            html, re.DOTALL | re.IGNORECASE):
        try:
            data = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop()
            if not isinstance(node, dict):
                continue
            offers = node.get("offers")
            if isinstance(offers, list) and offers:
                offers = offers[0]
            if isinstance(offers, dict):
                p = offers.get("price") or offers.get("lowPrice")
                if p:
                    try:
                        return float(str(p).replace(",", "")), \
                            str(offers.get("priceCurrency", "INR"))
                    except ValueError:
                        pass
            stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
    # 2. price meta tags / itemprop
    for pat in (
            r'(?:og|product):price:amount["\']?\s+content=["\']([\d.,]+)',
            r'content=["\']([\d.,]+)["\'][^>]+(?:og|product):price:amount',
            r'itemprop=["\']price["\'][^>]*content=["\']([\d.,]+)',
    ):
        m = re.search(pat, html, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace(",", "")), "INR"
            except ValueError:
                pass
    # 3. visible rupee amounts — take the most repeated one (usually the
    # actual price; one-offs are shipping, EMI etc.)
    amounts = re.findall(r'(?:₹|Rs\.?|INR)\s*([\d,]{2,12})(?:\.\d\d)?', html)
    counts: dict[float, int] = {}
    for a in amounts:
        try:
            v = float(a.replace(",", ""))
        except ValueError:
            continue
        if 50 <= v <= 10_000_000:
            counts[v] = counts.get(v, 0) + 1
    if counts:
        best = max(counts.items(), key=lambda kv: kv[1])
        return best[0], "INR"
    return None, "INR"


def _title(html: str) -> str:
    m = re.search(r'og:title["\']?\s+content=["\']([^"\']{3,150})', html,
                  re.IGNORECASE)
    if not m:
        m = re.search(r'<title[^>]*>([^<]{3,150})', html, re.IGNORECASE)
    return (m.group(1).strip() if m else "").replace("&amp;", "&")


def _push(title: str, body: str) -> None:
    try:
        from core.config import WEBHOOK_SECRET
        payload = json.dumps({"title": title, "body": body[:200],
                              "url": "/"}).encode("utf-8")
        urlopen(Request("http://localhost:8090/api/push/send", data=payload,
                        headers={"Content-Type": "application/json",
                                 "X-Secret": WEBHOOK_SECRET}),
                timeout=8)
    except Exception as e:
        logger.warning(f"price_watch: push failed: {e}")


# ── public API ──────────────────────────────────────────────────────────

def add(url: str, name: str = "") -> str:
    url = url.strip()
    if not url.startswith("http"):
        return "[error] that doesn't look like a product URL"
    try:
        html = _fetch(url)
    except Exception as e:
        return f"[error] couldn't open the page: {e}"
    price, currency = _extract_price(html)
    name = (name or _title(html) or url)[:150]
    with _conn() as c:
        if c.execute("SELECT 1 FROM items WHERE url=?", (url,)).fetchone():
            return f"already tracking {name!r}"
        cur = c.execute(
            "INSERT INTO items (name,url,currency,created_ts) VALUES (?,?,?,?)",
            (name, url, currency, time.time()))
        if price is not None:
            c.execute("INSERT INTO prices VALUES (?,?,?)",
                      (cur.lastrowid, time.time(), price))
    if price is None:
        return (f"tracking {name!r} — but I couldn't read a price off the "
                f"page yet (bot-wall?). I'll keep trying on the schedule.")
    return f"tracking {name!r} — current price {currency} {price:,.0f}"


def remove(what: str) -> str:
    what = str(what).strip()
    with _conn() as c:
        row = c.execute(
            "SELECT id, name FROM items WHERE active=1 AND"
            " (CAST(id AS TEXT)=? OR name LIKE ?) LIMIT 1",
            (what, f"%{what}%")).fetchone()
        if not row:
            return f"[error] no tracked item matching {what!r}"
        c.execute("UPDATE items SET active=0 WHERE id=?", (row[0],))
    return f"stopped tracking {row[1]!r}"


def items_list() -> str:
    with _conn() as c:
        rows = c.execute("""
            SELECT i.id, i.name, i.currency,
                   (SELECT price FROM prices WHERE item_id=i.id
                    ORDER BY ts DESC LIMIT 1),
                   (SELECT MIN(price) FROM prices WHERE item_id=i.id)
            FROM items i WHERE i.active=1 ORDER BY i.id""").fetchall()
    if not rows:
        return ("(not tracking anything yet — send me a product link: "
                "'track this <url>')")
    out = []
    for iid, name, cur, last, low in rows:
        p = f"{cur} {last:,.0f}" if last is not None else "price unknown"
        lowtxt = f", lowest seen {cur} {low:,.0f}" if low is not None else ""
        out.append(f"#{iid} {name} — {p}{lowtxt}")
    return "\n".join(out)


def check_all() -> dict:
    """Re-price every active item; push on drops. Called by n8n."""
    checked = alerts = failures = 0
    with _conn() as c:
        items = c.execute(
            "SELECT id, name, url, currency FROM items WHERE active=1").fetchall()
    for iid, name, url, currency in items:
        checked += 1
        try:
            price, _ = _extract_price(_fetch(url))
        except Exception as e:
            logger.info(f"price_watch: fetch failed for #{iid} {name}: {e}")
            failures += 1
            continue
        if price is None:
            failures += 1
            continue
        with _conn() as c:
            prev = c.execute(
                "SELECT price FROM prices WHERE item_id=? ORDER BY ts DESC LIMIT 1",
                (iid,)).fetchone()
            c.execute("INSERT INTO prices VALUES (?,?,?)",
                      (iid, time.time(), price))
        if prev and prev[0] and price < prev[0]:
            pct = (prev[0] - price) / prev[0] * 100
            if pct >= DROP_ALERT_PCT:
                alerts += 1
                _push(f"📉 price drop: {name[:60]}",
                      f"{currency} {prev[0]:,.0f} → {currency} {price:,.0f} "
                      f"(-{pct:.0f}%)")
    res = {"checked": checked, "alerts": alerts, "failures": failures}
    logger.info(f"price_watch: {res}")
    return res
