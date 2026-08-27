"""tools/free_api.py — data-driven REST skills for free / no-key public APIs.

Each API is a SPEC dict:
    name          skill name the model sees
    description   one-line purpose (the model's routing cue)
    category      registry category
    always_on     in the system prompt every turn? (default False)
    tags          search tags
    params        JSON-Schema "properties" fragment for the model's args
    required      list of required arg names
    build(args)   -> (method, url, params, headers, body, files)
                    the only place request shape is decided
    render(json, args) -> str
                    the only place the response is shaped for Telegram
    timeout       seconds (default 15)

build_skill(spec) -> (fn, parameters_schema) builds the Skill-compatible
callable. The framework owns: request execution, User-Agent, timeout,
HTTP-error / non-200 / empty / exception handling (all -> a "❌ ..." or
friendly "nothing found" string), and render-exception safety. Adding a
new free no-key API is ONE descriptor — not a new file, not hand-copied
plumbing. This is the generator the user asked for: one framework, many
descriptors, one shared test harness.

Skills exposed (initial set):
    weather       — Open-Meteo (geocoded): current conditions + 2-day forecast
    anime_lookup  — Jikan (MyAnimeList): anime or manga search, score, episodes
    anime_trace   — trace.moe: identify an anime from a screenshot URL or local file

Written 2026-08-11 because all three are no-key, high-value for a personal
Telegram agent, and the list at github.com/public-apis/public-apis has
~768 more no-auth APIs that can become descriptors on this same framework.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)

_UA = "ZaraBot/1.0 (+https://github.com/youruser)"
_LATLON_RE = re.compile(r"^-?\d+\.?\d*\s*,\s*-?\d+\.?\d*$")


# ---------------------------------------------------------------------------
# WMO weather-code -> short text (Open-Meteo uses these)
# ---------------------------------------------------------------------------
_WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle",
    56: "Freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Rain showers", 81: "Heavy showers", 82: "Violent showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm + hail", 99: "Severe thunderstorm + hail",
}


def _wmo(code: Any) -> str:
    try:
        return _WMO.get(int(code), f"Weather code {code}")
    except (TypeError, ValueError):
        return "Unknown"


def _clip(s: str, n: int = 220) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# SPEC 1 — weather (Open-Meteo, no key)
# ---------------------------------------------------------------------------
def _weather_build(args):
    loc = str(args.get("location", "")).strip()
    if not loc:
        raise ValueError("give a city name or 'lat,lon'")
    if _LATLON_RE.match(loc):
        lat, lon = [x.strip() for x in loc.split(",")]
        place = f"{lat}, {lon}"
    else:
        # geocode via Open-Meteo's free geocoding endpoint
        g = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
            headers={"User-Agent": _UA}, timeout=10,
        )
        g.raise_for_status()
        hits = g.json().get("results") or []
        if not hits:
            raise ValueError(f"couldn't find a place called '{loc}'")
        h = hits[0]
        lat, lon = h["latitude"], h["longitude"]
        place = f"{h.get('name', loc)}" + (
            f", {h['country']}" if h.get("country") else "")
    params = {
        "latitude": lat, "longitude": lon,
        "current": ("temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "weather_code,wind_speed_10m,wind_direction_10m,is_day"),
        "daily": ("weather_code,temperature_2m_max,temperature_2m_min,"
                  "sunrise,sunset,precipitation_probability_max"),
        "timezone": "auto", "forecast_days": 3,
    }
    return ("GET", "https://api.open-meteo.com/v1/forecast",
            params, {"User-Agent": _UA}, None, None, place)


def _weather_render(j, args):
    cur = j.get("current", {}) or {}
    daily = j.get("daily", {}) or {}
    place = args.get("_extra", "")
    code = cur.get("weather_code")
    temp = cur.get("temperature_2m")
    feel = cur.get("apparent_temperature")
    hum = cur.get("relative_humidity_2m")
    wind = cur.get("wind_speed_10m")
    night = cur.get("is_day", 1) == 0
    head = f"🌤️ {'Tonight' if night else 'Now'} in {place}" if place else "🌤️ Weather"
    lines = [head]
    if temp is not None:
        lines.append(f"{_wmo(code)} · {temp}°C (feels {feel}°C)")
    if hum is not None or wind is not None:
        bits = []
        if hum is not None:
            bits.append(f"humidity {hum}%")
        if wind is not None:
            bits.append(f"wind {wind} km/h")
        lines.append(" · ".join(bits))
    dmax = daily.get("temperature_2m_max") or []
    dmin = daily.get("temperature_2m_min") or []
    dcode = daily.get("weather_code") or []
    dpp = daily.get("precipitation_probability_max") or []
    for i in range(min(3, len(dmax))):
        hi, lo, c, pp = (
            dmax[i] if i < len(dmax) else None,
            dmin[i] if i < len(dmin) else None,
            dcode[i] if i < len(dcode) else None,
            dpp[i] if i < len(dpp) else None,
        )
        label = "Today" if i == 0 else ("Tomorrow" if i == 1 else "Day after")
        rain = f" · 💧{pp}%" if pp is not None else ""
        if hi is not None:
            lines.append(f"{label}: {_wmo(c)} · {lo}–{hi}°C{rain}")
    sr = daily.get("sunrise") or []
    ss = daily.get("sunset") or []
    if sr and ss:
        lines.append(f"🌅 {str(sr[0])[11:16]} · 🌇 {str(ss[0])[11:16]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SPEC 2 — anime_lookup (Jikan / MyAnimeList, no key)
# ---------------------------------------------------------------------------
def _jikan_build(args):
    q = str(args.get("query", "")).strip()
    if not q:
        raise ValueError("give an anime or manga title to look up")
    kind = str(args.get("kind", "anime")).strip().lower()
    if kind not in ("anime", "manga"):
        kind = "anime"
    limit = int(args.get("limit", 5) or 5)
    limit = max(1, min(limit, 10))
    params = {"q": q, "sfw": "true", "limit": limit,
              "order_by": "members", "sort": "desc"}
    return ("GET", f"https://api.jikan.moe/v4/{kind}",
            params, {"User-Agent": _UA}, None, None, kind)


def _jikan_render(j, args):
    kind = args.get("_extra", "anime")
    data = j.get("data", []) or []
    if not data:
        return f"🔎 No {kind} found for '{args.get('query','')}'."
    unit = "eps" if kind == "anime" else "chapters"
    lines = [f"🔖 {kind.title()} matches for '{args.get('query','')}':\n"]
    for i, d in enumerate(data[:5], 1):
        title = d.get("title") or d.get("title_english") or "?"
        scores = d.get("scored") or d.get("score")
        score = f" · ⭐{scores:.2f}" if isinstance(scores, (int, float)) else ""
        yr = (d.get("year") or
              (d.get("aired", {}) or {}).get("from", "")[:4] or
              (d.get("published", {}) or {}).get("from", "")[:4])
        ytxt = f" · {yr}" if yr else ""
        cnt = d.get("episodes") if kind == "anime" else d.get("chapters")
        ctxt = f" · {cnt} {unit}" if cnt else ""
        stat = (d.get("status") or "").replace("_", " ").lower()
        stxt = f" · {stat}" if stat else ""
        genres = ", ".join(g.get("name", "") for g in (d.get("genres", []) or [])[:3])
        gtxt = f" · {genres}" if genres else ""
        url = d.get("url") or f"https://myanimelist.net/{kind}.php?q="
        lines.append(f"{i}. **{title}**{score}{ytxt}{ctxt}{stxt}{gtxt}\n   {url}")
        syn = _clip(d.get("synopsis", ""), 200)
        if syn:
            lines.append(f"   _{syn}_")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SPEC 3 — anime_trace (trace.moe, no key)
# ---------------------------------------------------------------------------
def _trace_build(args):
    url = str(args.get("image_url", "")).strip()
    path = str(args.get("file_path", "")).strip()
    if not url and not path:
        raise ValueError("give an image_url (public URL) or file_path (local screenshot)")
    if url:
        return ("GET", "https://api.trace.moe/search",
                {"url": url, "anilistInfo": "true"},
                {"User-Agent": _UA}, None, None, None)
    # local file -> multipart POST
    f = open(path, "rb")
    return ("POST", "https://api.trace.moe/search",
            {"anilistInfo": "true"},
            {"User-Agent": _UA}, None, {"image": f}, None)


def _trace_render(j, args):
    res = j.get("result") or []
    if not res:
        return "🎬 No anime matched that image."
    best = res[0]
    sim = best.get("similarity", 0) or 0
    pct = sim * 100
    conf = "high" if sim >= 0.85 else ("plausible" if sim >= 0.5 else "low — maybe a wrong match")
    ani = best.get("anilist", {}) or {}
    title = (ani.get("title") or {}).get("romaji") or \
            (ani.get("title") or {}).get("native") or \
            str(ani.get("id") or "?")
    mal = (ani.get("idMal") and
           f"https://myanimelist.net/anime/{ani['idMal']}")
    anilist_url = f"https://anilist.co/anime/{ani.get('id')}" if ani.get("id") else ""
    ep = best.get("episode")
    at = best.get("from", 0)
    mm = int(at // 60)
    ss = int(at % 60)
    lines = [f"🎬 Best match ({pct:.0f}% · {conf}):",
             f"**{title}**"]
    if ep:
        lines.append(f"Episode {ep} · ~{mm}:{ss:02d}")
    if anilist_url:
        lines.append(f"AniList: {anilist_url}")
    if mal:
        lines.append(f"MAL: {mal}")
    # a weak second candidate, if present and different
    if len(res) > 1 and res[1].get("similarity", 0) > 0.6:
        b2 = res[1]
        a2 = b2.get("anilist", {}) or {}
        t2 = (a2.get("title") or {}).get("romaji") or str(a2.get("id") or "?")
        lines.append(f"\nRunner-up ({b2['similarity']*100:.0f}%): {t2}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SPEC 4 — shorten (CleanURI, no key)
# ---------------------------------------------------------------------------
def _shorten_build(args):
    url = str(args.get("url", "")).strip()
    if not url or not url.lower().startswith(("http://", "https://")):
        raise ValueError("give a full http(s) URL to shorten")
    return ("POST", "https://cleanuri.com/api/v1/shorten", {},
            {"User-Agent": _UA}, {"url": url}, None, None)


def _shorten_render(j, args):
    if isinstance(j, dict) and j.get("result_url"):
        return f"🔗 {j['result_url']}"
    if isinstance(j, dict) and j.get("error"):
        return f"❌ shorten: {j['error']}"
    return "❌ shorten: no short URL returned"


# ---------------------------------------------------------------------------
# SPEC 5 — fx (Frankfurter, no key)
# ---------------------------------------------------------------------------
_CUR_RE = re.compile(r"^[A-Z]{3}$")


def _fx_build(args):
    frm = str(args.get("from_currency", "USD")).strip().upper()
    to = str(args.get("to_currency", "INR")).strip().upper()
    if not _CUR_RE.match(frm) or not _CUR_RE.match(to):
        raise ValueError("currencies must be 3-letter codes (USD, INR, EUR…)")
    date = str(args.get("date", "")).strip()
    params = {"base": frm, "symbols": to}
    if date and re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        url = f"https://api.frankfurter.dev/v1/{date}"
    else:
        url = "https://api.frankfurter.dev/v1/latest"
    return ("GET", url, params, {"User-Agent": _UA}, None, None, frm)


def _fx_render(j, args):
    base = j.get("base") or args.get("_base")
    date = j.get("date")
    rates = j.get("rates") or {}
    to = str(args.get("to_currency", "INR")).strip().upper()
    rate = rates.get(to)
    if rate is None:
        return f"❌ fx: no rate for {to}"
    try:
        amount = float(args.get("amount", 1) or 1)
    except (TypeError, ValueError):
        amount = 1.0
    converted = amount * rate
    adate = f" ({date})" if date else ""
    if amount == 1:
        return f"💱 1 {base} = {rate:.4f} {to}{adate}"
    return f"💱 {amount:g} {base} = {converted:.2f} {to} @ {rate:.4f}{adate}"


# ---------------------------------------------------------------------------
# SPEC 6 — food_facts (Open Food Facts, no key)
# ---------------------------------------------------------------------------
def _food_build(args):
    bc = str(args.get("barcode", "")).strip()
    if bc and bc.isdigit():
        return ("GET", f"https://world.openfoodfacts.org/api/v2/product/{bc}.json",
                {}, {"User-Agent": _UA}, None, None, bc)
    q = str(args.get("query", "")).strip()
    if q:
        return ("GET", "https://world.openfoodfacts.org/api/v2/search",
                {"product_name": q, "fields": "code,product_name,brands,quantity,"
                 "categories,nutriscore_grade,image_url,image_front_url",
                 "page_size": 5},
                {"User-Agent": _UA}, None, None, q)
    raise ValueError("give a barcode (digits) or a product name to search")


def _food_render(j, args):
    # barcode lookup path
    if args.get("_extra") and args["_extra"].isdigit():
        if j.get("status") != 1:
            return f"🍽️ No product found for barcode {args['_extra']}."
        p = j.get("product", {}) or {}
        name = p.get("product_name") or p.get("generic_name") or "(unknown product)"
        brands = p.get("brands") or ""
        qty = p.get("quantity") or ""
        grade = (p.get("nutriscore_grade") or "").lower()
        nut = p.get("nutriments", {}) or {}
        lines = [f"🍽️ **{name}**"]
        if brands:
            lines.append(f"Brand: {brands}")
        if qty:
            lines.append(f"Quantity: {qty}")
        if grade:
            lines.append(f"Nutri-Score: {grade.upper()}")
        bits = []
        for k, label in (("energy-kcal_100g", "energy"), ("fat_100g", "fat"),
                         ("sugars_100g", "sugar"), ("salt_100g", "salt")):
            v = nut.get(k)
            if v is not None:
                unit = "kcal" if "energy" in k else "g"
                bits.append(f"{label} {v}{unit}")
        if bits:
            lines.append("per 100g: " + " · ".join(bits))
        img = p.get("image_front_url") or p.get("image_url")
        if img:
            lines.append(f"📦 {img}")
        lines.append(f"https://world.openfoodfacts.org/product/{args['_extra']}")
        return "\n".join(lines)
    # name search path
    items = (j.get("products") or j.get("results") or [])[:5]
    if not items:
        return f"🍽️ No products found for '{args.get('_extra','')}'."
    out = [f"🍽️ Products for '{args.get('_extra','')}':\n"]
    for i, p in enumerate(items, 1):
        name = p.get("product_name") or "(unknown)"
        brands = p.get("brands") or ""
        grade = (p.get("nutriscore_grade") or "").upper()
        gtxt = f" · Nutri-Score {grade}" if grade else ""
        btxt = f" — {brands}" if brands else ""
        code = p.get("code") or ""
        link = f"https://world.openfoodfacts.org/product/{code}" if code else ""
        out.append(f"{i}. **{name}**{btxt}{gtxt}\n   {link}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SPEC 7 — space_news (Spaceflight News API, no key)
# ---------------------------------------------------------------------------
def _space_build(args):
    limit = int(args.get("limit", 5) or 5)
    limit = max(1, min(limit, 10))
    params = {"limit": limit}
    search = str(args.get("search", "")).strip()
    if search:
        params["search"] = search
    return ("GET", "https://api.spaceflightnewsapi.net/v4/articles/",
            params, {"User-Agent": _UA}, None, None, None)


def _space_render(j, args):
    items = j.get("results", []) or []
    if not items:
        return "🚀 No spaceflight news found."
    out = ["🚀 Spaceflight news:\n"]
    for i, a in enumerate(items[:10], 1):
        title = a.get("title") or "?"
        site = a.get("news_site") or ""
        pub = (a.get("published_at") or "")[:10]
        summary = _clip(a.get("summary", ""), 180)
        url = a.get("url") or ""
        stxt = f" · {site}" if site else ""
        ptxt = f" · {pub}" if pub else ""
        out.append(f"{i}. **{title}**{stxt}{ptxt}\n   {url}\n   _{summary}_")
    return "\n".join(out)



# ---------------------------------------------------------------------------
# SPEC 8 — wiki (Wikipedia REST summary, no key)
# ---------------------------------------------------------------------------
def _wiki_build(args):
    q = str(args.get("query", "")).strip()
    lang = str(args.get("lang", "en") or "en").strip().lower()[:5]
    if not q:
        raise ValueError("query is required")
    # Resolve to the best-matching real title via opensearch so approximate
    # or multi-word queries land on a page instead of a 404.
    title = q
    try:
        rs = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": q, "limit": 1,
                    "namespace": "0", "format": "json"},
            headers={"User-Agent": _UA}, timeout=10)
        if rs.status_code == 200:
            data = rs.json()
            if isinstance(data, list) and len(data) > 1 and data[1]:
                title = data[1][0]
    except Exception:
        pass
    slug = requests.utils.quote(title.replace(" ", "_"), safe="")
    return ("GET", f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{slug}",
            {}, {"User-Agent": _UA}, None, None, q)


def _wiki_render(j, args):
    if not isinstance(j, dict) or not j.get("extract"):
        return f"📚 No Wikipedia article found for '{args.get('_extra','')}'."
    title = j.get("title") or ""
    desc = j.get("description") or ""
    extract = j.get("extract") or ""
    url = (j.get("content_urls") or {}).get("desktop", {}).get("page") or ""
    head = f"📚 **{title}**" + (f" — _{desc}_" if desc else "")
    out = [head, "", _clip(extract, 600)]
    if url:
        out.append(f"\n🔗 {url}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SPEC 9 — book (Open Library search, no key)
# ---------------------------------------------------------------------------
def _book_build(args):
    q = str(args.get("query", "")).strip()
    if not q:
        raise ValueError("query is required")
    limit = max(1, min(int(args.get("limit", 3) or 3), 10))
    return ("GET", "https://openlibrary.org/search.json",
            {"q": q, "limit": limit,
             "fields": "key,title,author_name,first_publish_year,edition_count,isbn,language"},
            {"User-Agent": _UA}, None, None, q)


def _book_render(j, args):
    docs = j.get("docs") or []
    if not docs:
        return f"📖 No books found for '{args.get('_extra','')}'."
    out = [f"📖 Books for '{args.get('_extra','')}':\n"]
    for i, d in enumerate(docs[:10], 1):
        title = d.get("title") or "?"
        authors = ", ".join((d.get("author_name") or [])[:2])
        yr = d.get("first_publish_year") or ""
        ed = d.get("edition_count") or 0
        ol = f"https://openlibrary.org{d.get('key','')}"
        atxt = f" — {authors}" if authors else ""
        ytxt = f" ({yr})" if yr else ""
        etxt = f" · {ed} ed." if ed else ""
        out.append(f"{i}. **{title}**{atxt}{ytxt}{etxt}\n   {ol}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SPEC 10 — tv (TVMaze show search, no key)
# ---------------------------------------------------------------------------
def _tv_build(args):
    q = str(args.get("query", "")).strip()
    if not q:
        raise ValueError("query is required")
    return ("GET", "https://api.tvmaze.com/singlesearch/shows",
            {"q": q}, {"User-Agent": _UA}, None, None, q)


def _tv_render(j, args):
    if not isinstance(j, dict) or not j.get("name"):
        return f"📺 No TV show found for '{args.get('_extra','')}'."
    name = j.get("name")
    genres = ", ".join(j.get("genres") or [])
    status = j.get("status") or ""
    premiered = (j.get("premiered") or "")[:4]
    network = (j.get("network") or {}).get("name") or (j.get("webChannel") or {}).get("name") or ""
    rating = (j.get("rating") or {}).get("average")
    summary = _clip(re.sub("<[^>]+>", "", j.get("summary") or ""), 300)
    url = j.get("url") or ""
    parts = [f"📺 **{name}**"]
    bits = []
    if premiered:
        bits.append(premiered)
    if status:
        bits.append(status)
    if genres:
        bits.append(genres)
    if network:
        bits.append(network)
    if rating:
        bits.append(f"★ {rating}")
    if bits:
        parts.append(" · ".join(bits))
    if summary:
        parts.append(summary)
    if url:
        parts.append(f"🔗 {url}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# SPEC 11 — crypto (CoinGecko simple price, no key)
# ---------------------------------------------------------------------------
_CRYPTO_IDS = {
    "btc": "bitcoin", "bitcoin": "bitcoin",
    "eth": "ethereum", "ethereum": "ethereum",
    "sol": "solana", "solana": "solana",
    "xrp": "ripple", "ripple": "ripple",
    "ada": "cardano", "cardano": "cardano",
    "dot": "polkadot", "polkadot": "polkadot",
    "ltc": "litecoin", "litecoin": "litecoin",
    "bnb": "binancecoin",
    "doge": "dogecoin", "dogecoin": "dogecoin",
    "matic": "matic-network", "polygon": "matic-network",
    "usdt": "tether", "tether": "tether",
    "avax": "avalanche-2",
    "shib": "shiba-inu",
    "trx": "tron",
    "link": "chainlink",
    "uni": "uniswap",
}


def _crypto_build(args):
    coin = str(args.get("coin", "")).strip()
    if not coin:
        raise ValueError("coin is required (e.g. bitcoin, btc, ethereum, doge)")
    cur = str(args.get("currency", "usd") or "usd").strip().lower()
    cid = _CRYPTO_IDS.get(coin.lower(), coin.lower().replace(" ", "-"))
    return ("GET", "https://api.coingecko.com/api/v3/simple/price",
            {"ids": cid, "vs_currencies": cur,
             "include_24hr_change": "true", "include_last_updated_at": "true"},
            {"User-Agent": _UA}, None, None, coin)


def _crypto_render(j, args):
    if not isinstance(j, dict) or not j:
        return f"💰 No price found for '{args.get('_extra','')}'. Check the coin id (e.g. bitcoin)."
    cur = str(args.get("currency", "usd") or "usd").strip().lower()
    cid, data = next(iter(j.items()))
    price = data.get(cur)
    if price is None:
        return f"💰 {args.get('_extra','')} — no {cur.upper()} price."
    chg = data.get(f"{cur}_24h_change")
    ts = data.get("last_updated_at")
    chg_txt = f" · 24h {chg:+.2f}%" if chg is not None else ""
    when = ""
    if ts:
        import time as _t
        when = f" · {_t.strftime('%H:%M UTC', _t.gmtime(ts))}"
    return f"💰 {args.get('_extra','')} ({cid}): {price:,.2f} {cur.upper()}{chg_txt}{when}"


# ---------------------------------------------------------------------------
# SPEC 12 — quake (USGS earthquakes, no key)
# ---------------------------------------------------------------------------
def _quake_build(args):
    import datetime as _dt
    limit = max(1, min(int(args.get("limit", 5) or 5), 20))
    try:
        minmag = float(args.get("min_magnitude", 4.5) or 4.5)
    except (TypeError, ValueError):
        minmag = 4.5
    days = max(1, min(int(args.get("days", 1) or 1), 30))
    start = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=days)).strftime("%Y-%m-%d")
    return ("GET", "https://earthquake.usgs.gov/fdsnws/event/1/query",
            {"format": "geojson", "limit": limit, "minmagnitude": minmag,
             "starttime": start, "orderby": "time"},
            {"User-Agent": _UA}, None, None, None)


def _quake_render(j, args):
    feats = j.get("features") or []
    if not feats:
        return "🌐 No notable earthquakes in that window."
    out = [f"🌐 Recent earthquakes (M≥{args.get('min_magnitude', 4.5)}):\n"]
    import time as _t
    for i, f in enumerate(feats[:20], 1):
        p = f.get("properties") or {}
        mag = p.get("mag")
        place = p.get("place") or "?"
        url = p.get("url") or ""
        t = p.get("time")
        when = _t.strftime("%Y-%m-%d %H:%M UTC", _t.gmtime(t / 1000)) if t else ""
        tsu = " · 🌊 tsunami" if p.get("tsunami") else ""
        out.append(f"{i}. **M{mag}** {place} · {when}{tsu}\n   {url}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SPEC 13 — dog (Dog CEO random dog photo, no key)
# ---------------------------------------------------------------------------
def _dog_build(args):
    breed = str(args.get("breed", "")).strip().lower()
    if breed:
        return ("GET", f"https://dog.ceo/api/breed/{breed}/images/random",
                {}, {"User-Agent": _UA}, None, None, breed)
    return ("GET", "https://dog.ceo/api/breeds/image/random",
            {}, {"User-Agent": _UA}, None, None, "")


def _dog_render(j, args):
    msg = j.get("message") if isinstance(j, dict) else None
    if not msg:
        return "🐕 No dog pic right now."
    breed = args.get("_extra", "")
    cap = f" a {breed}" if breed else ""
    return f"🐕🐶 Here's{cap} doggo:\n{msg}"


# ---------------------------------------------------------------------------
# SPEC 14 — advice (Advice Slip, no key)
# ---------------------------------------------------------------------------
def _advice_build(args):
    return ("GET", "https://api.adviceslip.com/advice",
            {}, {"User-Agent": _UA}, None, None, None)


def _advice_render(j, args):
    slip = (j.get("slip") or {}) if isinstance(j, dict) else {}
    txt = slip.get("advice")
    if not txt:
        return "🧠 No advice right now."
    return f"🧠 {txt}"


# ---------------------------------------------------------------------------
# SPEC 15 — joke (official-joke-api, no key)
# ---------------------------------------------------------------------------
def _joke_build(args):
    typ = str(args.get("type", "")).strip().lower()
    if typ in ("programming", "general", "knock-knock"):
        return ("GET", f"https://official-joke-api.appspot.com/jokes/{typ}/random",
                {}, {"User-Agent": _UA}, None, None, typ)
    return ("GET", "https://official-joke-api.appspot.com/random_joke",
            {}, {"User-Agent": _UA}, None, None, "")


def _joke_render(j, args):
    obj = j[0] if isinstance(j, list) and j else j
    setup = obj.get("setup") if isinstance(obj, dict) else None
    punch = obj.get("punchline") if isinstance(obj, dict) else None
    if not setup:
        return "😂 No joke right now."
    typ = (obj.get("type") if isinstance(obj, dict) else "") or args.get("_extra") or ""
    ttxt = f" ({typ})" if typ else ""
    return f"😂{ttxt}\n{setup}\n\n👉 {punch}"


# ---------------------------------------------------------------------------
# SPEC 16 — hn (Hacker News via Algolia, no key)
# ---------------------------------------------------------------------------
def _hn_build(args):
    q = str(args.get("query", "")).strip()
    limit = max(1, min(int(args.get("limit", 5) or 5), 10))
    if q:
        return ("GET", "https://hn.algolia.com/api/v1/search",
                {"query": q, "hitsPerPage": limit},
                {"User-Agent": _UA}, None, None, q)
    return ("GET", "https://hn.algolia.com/api/v1/search",
            {"tags": "front_page", "hitsPerPage": limit},
            {"User-Agent": _UA}, None, None, "")


def _hn_render(j, args):
    hits = j.get("hits") or []
    if not hits:
        return f"🔻 No Hacker News hits for '{args.get('_extra','')}'."
    q = args.get("_extra", "")
    head = "🔻 Hacker News front page:\n" if not q else f"🔻 Hacker News for '{q}':\n"
    out = [head]
    for i, h in enumerate(hits[:10], 1):
        title = h.get("title") or "?"
        author = h.get("author") or ""
        pts = h.get("points") or 0
        url = h.get("url") or ""
        obj = h.get("objectID") or ""
        hn = f"https://news.ycombinator.com/item?id={obj}" if obj else ""
        link = url or hn
        out.append(f"{i}. **{title}** · {pts} pts · @{author}\n   {link}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SPEC table + framework
# ---------------------------------------------------------------------------

# --- added 2026-08-13 (public-apis batch) ---
# ---------------------------------------------------------------------------
# SPECs added 2026-08-13 (github.com/public-apis integration; no-key unless
# noted). Each verified working on the Pi before writing. See patch header.
# ---------------------------------------------------------------------------

def _holidays_build(args):
    import datetime as _dt
    cc = str(args.get("country", "IN") or "IN").strip().lower()[:2]
    if not cc.isalpha():
        cc = "in"
    try:
        year = int(args.get("year") or _dt.datetime.now().year)
    except (TypeError, ValueError):
        year = _dt.datetime.now().year
    return ("GET", f"https://caldays.com/api/holidays/{cc}/{year}",
            {}, {"User-Agent": _UA}, None, None, cc)


def _holidays_render(j, args):
    import datetime as _dt
    if not isinstance(j, dict) or not j.get("holidays"):
        return f"🗓 No public holidays found for {args.get('_extra','')!r}."
    country = j.get("country") or args.get("_extra", "")
    year = j.get("year", "")
    hols = j["holidays"]
    if args.get("next"):
        today = _dt.date.today()
        up = [h for h in hols
              if _dt.date.fromisoformat(h.get("date", "1900-01-01")) >= today]
        if not up:
            return (f"🗓 No upcoming public holidays in {country} {year} "
                    f"— the upstream calendar only carries the current year.")
        lead = f"🗓 Upcoming holidays ({country}):"
        hols = up[:8]
    else:
        lead = f"🗓 Public holidays ({country} {year}):"
        hols = hols[:15]
    out = [lead]
    for h in hols:
        out.append(f"• {h.get('date','?')} {h.get('name','?')}")
    return "\n".join(out)


def _sunrise_build(args):
    loc = str(args.get("location", "") or "City").strip() or "City"
    if _LATLON_RE.match(loc):
        lat, lon = [x.strip() for x in loc.split(",")]
        place = f"{lat}, {lon}"
    else:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": loc, "count": 1, "language": "en"},
                         headers={"User-Agent": _UA}, timeout=10)
        hits = (g.json() or {}).get("results") or []
        if not hits:
            raise ValueError(f"could not geocode {loc!r}")
        lat = str(hits[0]["latitude"]); lon = str(hits[0]["longitude"])
        place = hits[0].get("name", loc)
    url = f"https://api.sunrisesunset.io/json?lat={lat}&lng={lon}&date=today"
    return ("GET", url, {}, {"User-Agent": _UA}, None, None, place)


def _sunrise_render(j, args):
    r = (j or {}).get("results") or {}
    if not r:
        return "🌅 No sunrise/sunset data for that location."
    return (f"🌅 {args.get('_extra','')}\nSunrise {r.get('sunrise','?')} \u00b7 "
            f"Sunset {r.get('sunset','?')}\nSolar noon {r.get('solar_noon','?')} \u00b7 "
            f"Daylight {r.get('first_light','?')}\u2013{r.get('last_light','?')}")


def _define_build(args):
    word = str(args.get("word", "")).strip().lower()
    if not word:
        raise ValueError("give a word to define")
    if not re.match(r"^[a-z'-]+$", word):
        raise ValueError("give a single English word")
    return ("GET", f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}",
            {}, {"User-Agent": _UA}, None, None, word)


def _define_render(j, args):
    word = args.get("_extra", "")
    if not isinstance(j, list) or not j:
        return f"📖 No definition found for {word!r}."
    e = j[0]
    phon = e.get("phonetic") or next((p.get("text") for p in e.get("phonetics") or []
                                      if p.get("text")), "")
    out = [f"📖 {word}" + (f" {phon}" if phon else "")]
    n = 0
    for m in e.get("meanings") or []:
        if n >= 2:
            break
        pos = m.get("partOfSpeech", "")
        for d in m.get("definitions") or []:
            if n >= 2:
                break
            defn = _clip(d.get("definition", ""), 200)
            ex = f"\n   e.g. {_clip(d.get('example'),120)}" if d.get("example") else ""
            syn = ", ".join((d.get("synonyms") or [])[:4])
            syn = f"\n   syn: {syn}" if syn else ""
            out.append(f"({pos}) {defn}{ex}{syn}")
            n += 1
    return "\n".join(out) if n else f"📖 No definitions for {word!r}."


def _pincode_build(args):
    pin = str(args.get("pin", "")).strip()
    place = str(args.get("place", "")).strip()
    if pin:
        if not pin.isdigit():
            raise ValueError("pin must be numeric")
        return ("GET", f"https://api.postalpincode.in/pincode/{pin}",
                {}, {"User-Agent": _UA}, None, None, f"pincode {pin}")
    if place:
        return ("GET", f"https://api.postalpincode.in/postoffice/{requests.utils.quote(place)}",
                {}, {"User-Agent": _UA}, None, None, place)
    raise ValueError("give a pin or place")


def _pincode_render(j, args):
    if not isinstance(j, list) or not j:
        return "📮 No pincode data."
    blk = j[0]
    msg = blk.get("Message", "")
    pos = blk.get("PostOffice") or []
    if not pos:
        return f"📮 {msg}"
    out = [f"📮 {msg}"]
    for p in pos[:12]:
        out.append(f"\u2022 {p.get('Name','?')} ({p.get('BranchType','')}) \u2014 "
                   f"{p.get('DivisionName') or p.get('District','')}, {p.get('State','?')} {p.get('Pincode','')}")
    return "\n".join(out)


def _india_mf_build(args):
    code = str(args.get("scheme", "")).strip()
    query = str(args.get("query", "")).strip()
    if code:
        if not code.isdigit():
            raise ValueError("scheme must be a numeric scheme code")
        return ("GET", f"https://api.mfapi.in/mf/{code}",
                {}, {"User-Agent": _UA}, None, None, code)
    if query:
        return ("GET", "https://api.mfapi.in/mf",
                {}, {"User-Agent": _UA}, None, None, query)
    raise ValueError("give a scheme code or search query")


def _india_mf_render(j, args):
    extra = args.get("_extra", "")
    if isinstance(j, list) and j and isinstance(j[0], dict) and "schemeCode" in j[0]:
        q = (extra or "").lower()
        hits = [s for s in j if q in (s.get("schemeName") or "").lower()][:6]
        if not hits:
            return f"📊 No mutual fund schemes match {extra!r}."
        out = [f"📊 Mutual fund schemes matching {extra!r}:"]
        for s in hits:
            out.append(f"\u2022 {s.get('schemeName','?')} (code {s.get('schemeCode','?')})")
        out.append("Ask with scheme=<code> for the latest NAV.")
        return "\n".join(out)
    if isinstance(j, list) and j and isinstance(j[0], dict) and "nav" in j[0]:
        latest = j[-1]
        prev = j[-2] if len(j) > 1 else None
        chg = ""
        if prev:
            try:
                d = (float(latest["nav"]) - float(prev["nav"])) / float(prev["nav"]) * 100
                chg = f" \u00b7 prev {prev.get('date','?')} \u20b9{float(prev['nav']):,.2f} ({d:+.2f}%)"
            except (TypeError, ValueError, KeyError):
                pass
        return (f"📈 Mutual fund {extra}: latest NAV \u20b9{float(latest.get('nav',0)):,.2f} "
                f"on {latest.get('date','?')}{chg}")
    return f"📊 No mutual fund data for {extra!r}."


def _scrape_build(args):
    url = str(args.get("url", "")).strip()
    if not url:
        raise ValueError("give a URL to scrape")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    return ("GET", "https://api.microlink.io/",
            {"url": url}, {"User-Agent": _UA}, None, None, url)


def _scrape_render(j, args):
    if (j or {}).get("status") != "success":
        return f"🔗 Could not extract data from {args.get('_extra','')}."
    d = (j or {}).get("data") or {}
    title = d.get("title") or ""
    desc = _clip(d.get("description") or "", 220)
    author = d.get("author") or ""
    img = d.get("image") or {}
    imgurl = img.get("url") if isinstance(img, dict) else img
    out = [f"🔗 {title}" if title else "🔗 (no title)"]
    if author:
        out.append(f"by {author}")
    if desc:
        out.append(desc)
    if imgurl:
        out.append(f"🖼 {imgurl}")
    out.append(args.get("_extra", ""))
    return "\n".join(out)


def _jobs_remote_build(args):
    page = max(1, int(args.get("page", 1) or 1))
    return ("GET", "https://www.arbeitnow.com/api/job-board-api",
            {"page": page}, {"User-Agent": _UA}, None, None, None)


def _jobs_remote_render(j, args):
    data = (j or {}).get("data") or []
    if not data:
        return "💼 No remote jobs found right now."
    q = str(args.get("query", "") or "").strip().lower()
    if q:
        data = [x for x in data if q in (str(x.get("title", "")) + " " +
                str(x.get("company_name", "")) + " " + " ".join(x.get("tags") or [])).lower()]
    if not data:
        return f"💼 No remote jobs matching {q!r}."
    limit = max(1, min(int(args.get("limit", 5) or 5), 10))
    out = [f"💼 Remote jobs ({len(data)} shown):"]
    for x in data[:limit]:
        loc = x.get("location") or "?"
        rem = " \u00b7 remote" if x.get("remote") else ""
        out.append(f"\u2022 {x.get('title','?')} \u2014 {x.get('company_name','?')} ({loc}{rem})\n  {x.get('url','')}")
    return "\n".join(out)


def _screenshot_build(args):
    url = str(args.get("url", "")).strip()
    if not url:
        raise ValueError("give a URL to screenshot")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    return ("GET", f"https://image.thum.io/get/{url}",
            {}, {"User-Agent": _UA}, None, None, url)


def _screenshot_render(j, args):
    # thum.io returns a PNG (payload = r.text binary, ignored). Hand back the
    # image URL — Telegram renders image-URL links as inline previews.
    url = args.get("_extra", "")
    return f"📸 Screenshot of {url}:\nhttps://image.thum.io/get/{url}"


def _news_api_build(args):
    import os
    key = os.environ.get("NEWS_API_KEY", "").strip()
    if not key:
        raise ValueError("set NEWS_API_KEY in .agent_env (newsapi.org free key)")
    cc = str(args.get("country", "in") or "in").strip().lower()[:2]
    cat = str(args.get("category", "") or "").strip().lower()
    n = max(1, min(int(args.get("limit", 5) or 5), 10))
    params = {"country": cc, "pageSize": n, "apiKey": key}
    if cat in ("business", "entertainment", "general", "health",
               "science", "sports", "technology"):
        params["category"] = cat
    q = str(args.get("query", "") or "").strip()
    if q:
        params["q"] = q
    return ("GET", "https://newsapi.org/v2/top-headlines",
            params, {"User-Agent": _UA}, None, None, f"{cc}/{cat or 'all'}")


def _news_api_render(j, args):
    if (j or {}).get("status") == "error":
        return f"📰 News API error: {j.get('message','unknown')}"
    arts = (j or {}).get("articles") or []
    if not arts:
        return f"📰 No articles for {args.get('_extra','')}."
    out = [f"📰 Top news ({args.get('_extra','')}):"]
    for a in arts[:10]:
        src = (a.get("source") or {}).get("name") or ""
        out.append(f"\u2022 {a.get('title','?')}" + (f" \u2014 {src}" if src else "") +
                   f"\n  {a.get('url','')}")
    return "\n".join(out)

def _country_build(args):
    import urllib.parse as _up
    q = str(args.get("country", "") or args.get("name", "") or "").strip()
    if not q:
        q = "IN"
    if len(q) in (2, 3) and q.isalpha():
        code = q.upper()
        return ("GET", f"https://api.worldbank.org/v2/country/{code}?format=json",
                {}, {"User-Agent": _UA, "Accept": "application/json"}, None, None,
                ("code", code))
    enc = _up.quote(q.lower())
    return ("GET", f"https://api.worldbank.org/v2/country?format=json&per_page=320",
            {}, {"User-Agent": _UA, "Accept": "application/json"}, None, None,
            ("name", q))


def _country_render(j, args):
    if not isinstance(j, list) or len(j) < 2 or not isinstance(j[1], list):
        msg = ""
        if isinstance(j, list) and j and isinstance(j[0], dict):
            m = j[0].get("message")
            if isinstance(m, list) and m:
                msg = str(m[0].get("value", ""))
            elif isinstance(m, str):
                msg = m
        return f"\u274c country: {msg or 'unexpected response'}"
    extra = args.get("_extra", ("code", ""))
    mode, q = (extra if isinstance(extra, tuple) else ("code", extra))
    rows = j[1]

    def _real(r):
        iso = r.get("iso2Code", "")
        reg = (r.get("region") or {}).get("id", "")
        return len(iso) == 2 and iso.isalpha() and reg != "NA"

    def _line(r):
        name = r.get("name", "?")
        cap = r.get("capitalCity") or "\u2014"
        reg = (r.get("region") or {}).get("value") or "\u2014"
        inc = (r.get("incomeLevel") or {}).get("value") or "\u2014"
        iso = r.get("iso2Code", "")
        lat = r.get("latitude") or ""
        lon = r.get("longitude") or ""
        out = f"\U0001f310 {name} ({iso}): {cap} | {reg} | {inc}"
        if lat:
            out += f" | {lat},{lon}"
        return out

    if mode == "code":
        if not rows:
            return f"\U0001f50d No country with code {q!r}."
        r = rows[0]
        if not _real(r):
            return f"\U0001f50d {q!r} is an aggregate, not a country."
        return _line(r)
    # name filter
    ql = q.lower()
    hits = [r for r in rows if _real(r) and ql in r.get("name", "").lower()]
    if not hits:
        return f"\U0001f50d No country found matching {q!r}."
    return "\n".join(_line(r) for r in hits[:8])


def _ann_build(args):
    import urllib.parse as _up
    kind = str(args.get("kind", "anime") or "anime").strip().lower()
    if kind not in ("anime", "manga"):
        kind = "anime"
    name = (str(args.get("name", "") or args.get("anime", "")
                or args.get("title", "") or "")).strip()
    if not name:
        return ("GET", "https://www.animenewsnetwork.com/encyclopedia/api.xml?anime=~",
                {}, {"User-Agent": _UA}, None, None, ("anime", ""))
    enc = _up.quote(name)
    return ("GET", f"https://www.animenewsnetwork.com/encyclopedia/api.xml?{kind}=~{enc}",
            {}, {"User-Agent": _UA}, None, None, (kind, name))


def _ann_render(j, args):
    import xml.etree.ElementTree as _ET
    extra = args.get("_extra", ("anime", ""))
    kind, name = (extra if isinstance(extra, tuple) else ("anime", extra))
    if not isinstance(j, str) or not j.strip():
        return f"\U0001f50d No {kind} found for {name!r}."
    try:
        root = _ET.fromstring(j)
    except Exception as e:
        return f"\u274c animenewsnetwork: could not parse XML ({e})"
    kids = [c for c in root if c.tag in ("anime", "manga")]
    if not kids:
        return f"\U0001f50d No {kind} found for {name!r}."
    out = [f"\U0001f4da ANN {kind} matches for {name!r}:"]
    for c in kids[:8]:
        nm = c.get("name", "?")
        ty = c.get("type", "")
        prec = c.get("precision", "")
        tag = ty + (f" ({prec})" if prec and prec != ty else "")
        out.append(f"\u2022 {nm} [{tag}]" if tag else f"\u2022 {nm}")
    if len(kids) == 1:
        c = kids[0]
        plot = next((i.text for i in c.findall("info")
                     if i.get("type") == "Plot Summary"), None)
        if plot:
            out.append("\U0001f4dd " + _clip(plot, 300))
    return "\n".join(out)


def _pin_dns(host):
    """Pin a host's IPv4 via public resolvers (utils.dns_fallback) so MagicDNS
    IPv6-only / unresolvable hosts work with plain requests.get. No-op if the
    module is unavailable or the pin fails (the request then degrades to an
    honest framework error)."""
    try:
        from utils.dns_fallback import ensure_resolvable
        return bool(ensure_resolvable(host))
    except Exception:
        return False


def _nekosbest_build(args):
    _pin_dns("nekos.best")
    cat = str(args.get("category", "neko") or "neko").strip().lower() or "neko"
    cat = "".join(c for c in cat if c.isalnum())
    if not cat:
        cat = "neko"
    try:
        n = int(args.get("amount", 1) or 1)
    except (TypeError, ValueError):
        n = 1
    n = max(1, min(20, n))
    return ("GET", f"https://nekos.best/api/v2/{cat}",
            {"amount": str(n)},
            {"User-Agent": _UA, "Accept": "application/json"}, None, None, (cat, n))


def _nekosbest_render(j, args):
    extra = args.get("_extra", ("neko", 1))
    cat = extra[0] if isinstance(extra, tuple) else "neko"
    if not isinstance(j, dict) or not j.get("results"):
        return f"\U0001f431 no nekos.best results for category {cat!r}."
    urls = [r.get("url") for r in j["results"] if r.get("url")]
    if not urls:
        return f"\U0001f431 nekos.best returned no image url for {cat!r}."
    return "\n".join(urls)


SPECS: list[dict] = [
    {
        "name": "weather",
        "description": (
            "Current weather + a 2-day forecast for any city or 'lat,lon'. "
            "Use when Owner asks about weather, temperature, will it rain, "
            "mausam kaisa hai, etc. No key needed. Returns a compact report; "
            "you can quote it back as-is."),
        "category": "weather",
        "always_on": True,
        "tags": ["weather", "temperature", "forecast", "rain", "mausam", "climate"],
        "params": {
            "location": {"type": "string",
                         "description": "city name (e.g. 'Mumbai', 'Tokyo') or 'lat,lon'"},
            "limit": {"type": "integer", "default": 3},
        },
        "required": ["location"],
        "build": _weather_build,
        "render": _weather_render,
        "timeout": 15,
    },
    {
        "name": "anime_lookup",
        "description": (
            "Look up an anime or manga on MyAnimeList — title, score, year, "
            "episode/chapter count, status, genres, a MAL link, and a short "
            "synopsis. kind='anime' (default) or 'manga'. Use when Owner names "
            "a show/manga and wants info, ratings, or what it is — complements "
            "manga_search (MangaDex) when he wants MAL scores or a manga's MAL page."),
        "category": "anime",
        "always_on": True,
        "tags": ["anime", "manga", "myanimelist", "mal", "score", "rating",
                 "synopsis", "lookup", "info"],
        "params": {
            "query": {"type": "string", "description": "anime or manga title"},
            "kind": {"type": "string", "enum": ["anime", "manga"], "default": "anime"},
            "limit": {"type": "integer", "default": 5,
                      "description": "how many matches (max 10)"},
        },
        "required": ["query"],
        "build": _jikan_build,
        "render": _jikan_render,
        "timeout": 15,
    },
    {
        "name": "anime_trace",
        "description": (
            "Identify which anime a screenshot is from — returns the show, "
            "episode, approximate timestamp, and a confidence %. Pass "
            "image_url (a public image URL) or file_path (a local screenshot "
            "file on this machine, e.g. a Telegram photo Zara saved). Use when "
            "Owner sends an anime screenshot/clip frame and asks 'ye kaunsa "
            "anime hai' or 'what show is this from'."),
        "category": "anime",
        "always_on": False,
        "tags": ["anime", "trace", "screenshot", "identify", "reverse search",
                 "scene", "which anime", "kaunsa"],
        "params": {
            "image_url": {"type": "string",
                          "description": "public URL of the screenshot"},
            "file_path": {"type": "string",
                          "description": "local file path of the screenshot, if no URL"},
        },
        "required": [],
        "build": _trace_build,
        "render": _trace_render,
        "timeout": 30,
    },
    {
        "name": "shorten",
        "description": (
            "Shorten a long URL into a compact shareable link (CleanURI, "
            "no key). Use when Owner wants a short link for a long URL, or "
            "when you're about to send a very long link into chat and a "
            "tidy one would read better. Pass the full http(s) URL."),
        "category": "utility",
        "always_on": False,
        "tags": ["url", "shorten", "short link", "share", "link", "cleanuri"],
        "params": {
            "url": {"type": "string", "description": "full http(s) URL to shorten"},
        },
        "required": ["url"],
        "form": True,
        "build": _shorten_build,
        "render": _shorten_render,
        "timeout": 15,
    },
    {
        "name": "fx",
        "description": (
            "Currency exchange rate (Frankfurter / ECB, no key). Convert an "
            "amount between currencies — e.g. USD to INR, EUR to USD. "
            "from_currency / to_currency are 3-letter codes; amount defaults "
            "to 1; optional date YYYY-MM-DD for a historical rate. Use when "
            "Owner asks 'USD kitne ka hai', 'convert 500 EUR to INR', or any "
            "FX question."),
        "category": "finance",
        "always_on": True,
        "tags": ["currency", "fx", "exchange", "rate", "usd", "inr", "eur",
                 "convert", "forex", "money"],
        "params": {
            "from_currency": {"type": "string", "default": "USD",
                              "description": "3-letter code, e.g. USD"},
            "to_currency": {"type": "string", "default": "INR",
                            "description": "3-letter code, e.g. INR"},
            "amount": {"type": "number", "default": 1},
            "date": {"type": "string",
                     "description": "optional YYYY-MM-DD for a historical rate"},
        },
        "required": [],
        "build": _fx_build,
        "render": _fx_render,
        "timeout": 15,
    },
    {
        "name": "food_facts",
        "description": (
            "Look up a packaged food product by BARCODE (the digits under "
            "the strip) or by name — returns brand, quantity, Nutri-Score, "
            "key nutrition per 100g, and an image. Open Food Facts, no key. "
            "Pairs with vision: when Owner sends a photo of a product's "
            "barcode, read the digits and pass them as `barcode`. Use for "
            "'ye kya hai', 'is this healthy', 'nutrition of <product>'."),
        "category": "food",
        "always_on": False,
        "tags": ["food", "barcode", "nutrition", "nutriscore", "product",
                 "open food facts", "grocery", "healthy", "calories"],
        "params": {
            "barcode": {"type": "string",
                        "description": "product barcode digits (EAN/UPC)"},
            "query": {"type": "string",
                      "description": "product name to search, if no barcode"},
        },
        "required": [],
        "build": _food_build,
        "render": _food_render,
        "timeout": 15,
    },
    {
        "name": "space_news",
        "description": (
            "Latest spaceflight news — NASA, SpaceX, missions, astronomy. "
            "Spaceflight News API, no key. Use when Owner asks about space "
            "news, 'kya naya hai space mein', NASA, SpaceX, or any "
            "spaceflight headline. Optional `search` filters by keyword."),
        "category": "news",
        "always_on": False,
        "tags": ["news", "space", "spaceflight", "nasa", "spacex", "astronomy",
                 "rockets", "missions", "science"],
        "params": {
            "limit": {"type": "integer", "default": 5,
                      "description": "how many headlines (max 10)"},
            "search": {"type": "string",
                       "description": "optional keyword filter"},
        },
        "required": [],
        "build": _space_build,
        "render": _space_render,
        "timeout": 15,
    },
    {
        "name": "wiki",
        "description": (
            "Look up a topic on Wikipedia and return a concise summary with a "
            "link. Use for any factual question — people, places, concepts, "
            "history, science, countries, companies — when Owner wants a quick "
            "explainer. lang defaults to 'en'. Complements the mangadex/anime "
            "skills for non-anime knowledge."),
        "category": "reference",
        "always_on": False,
        "tags": ["wikipedia", "wiki", "lookup", "explain", "summary", "knowledge",
                 "who is", "what is", "country", "history", "science"],
        "params": {
            "query": {"type": "string", "description": "topic to look up"},
            "lang": {"type": "string", "default": "en",
                     "description": "Wikipedia language code (en, hi, es…)"},
        },
        "required": ["query"],
        "build": _wiki_build,
        "render": _wiki_render,
        "timeout": 15,
    },
    {
        "name": "book",
        "description": (
            "Search Open Library for a book by title or author — returns "
            "title, author(s), first publish year, edition count, and an "
            "Open Library link. Use when Owner asks about a book, who wrote "
            "it, or wants a reading link. No key."),
        "category": "reference",
        "always_on": False,
        "tags": ["book", "books", "openlibrary", "author", "title", "isbn",
                 "reading", "library", "novel"],
        "params": {
            "query": {"type": "string", "description": "book title or author"},
            "limit": {"type": "integer", "default": 3,
                      "description": "how many matches (max 10)"},
        },
        "required": ["query"],
        "build": _book_build,
        "render": _book_render,
        "timeout": 15,
    },
    {
        "name": "tv",
        "description": (
            "Look up a TV show on TVMaze — name, year, status, genres, "
            "network, rating, a short summary, and a link. Use when Owner "
            "names a TV show (not anime) and wants info, where to watch, or "
            "what it is. Complements anime_lookup for live-action/ western TV."),
        "category": "entertainment",
        "always_on": False,
        "tags": ["tv", "television", "show", "tvmaze", "series", "drama",
                 "episode", "where to watch", "imdb"],
        "params": {
            "query": {"type": "string", "description": "TV show name"},
        },
        "required": ["query"],
        "build": _tv_build,
        "render": _tv_render,
        "timeout": 15,
    },
    {
        "name": "crypto",
        "description": (
            "Get the current price of a cryptocurrency in USD (or another "
            "currency) with 24h change, via CoinGecko. Accepts common names/"
            "symbols (bitcoin, btc, ethereum, eth, doge, sol…) or a CoinGecko "
            "slug. Use when Owner asks about crypto price, 'bitcoin kitna hai', "
            "etc. No key."),
        "category": "finance",
        "always_on": True,
        "tags": ["crypto", "cryptocurrency", "bitcoin", "ethereum", "price",
                 "coingecko", "btc", "eth", "doge", "token", "coin", "web3"],
        "params": {
            "coin": {"type": "string",
                     "description": "coin name/symbol (bitcoin, btc, ethereum, doge) or CoinGecko slug"},
            "currency": {"type": "string", "default": "usd",
                         "description": "quote currency (usd, inr, eur…)"},
        },
        "required": ["coin"],
        "build": _crypto_build,
        "render": _crypto_render,
        "timeout": 15,
    },
    {
        "name": "quake",
        "description": (
            "List recent significant earthquakes worldwide from the USGS feed "
            "— magnitude, location, time, and a link, with a tsunami flag if "
            "set. Defaults to M≥4.5 in the last day. Use when Owner asks about "
            "earthquakes, 'kaunsa quake hua', or a specific region's seismic "
            "activity. No key."),
        "category": "news",
        "always_on": False,
        "tags": ["earthquake", "quake", "seismic", "usgs", "disaster",
                 "tremor", "magnitude", "tsunami", "geology"],
        "params": {
            "limit": {"type": "integer", "default": 5,
                      "description": "how many events (max 20)"},
            "min_magnitude": {"type": "number", "default": 4.5,
                              "description": "minimum magnitude (lower = more, noisier)"},
            "days": {"type": "integer", "default": 1,
                     "description": "look back this many days (max 30)"},
        },
        "required": [],
        "build": _quake_build,
        "render": _quake_render,
        "timeout": 15,
    },
    {
        "name": "dog",
        "description": (
            "Send a random cute dog photo (optionally of a specific breed) "
            "from Dog CEO. A light/fun one — use when Owner is bored, wants a "
            "mood-lifter, or just asks for a dog pic. No key."),
        "category": "fun",
        "always_on": False,
        "tags": ["dog", "doggo", "puppy", "photo", "cute", "fun", "meme",
                 "breed", "random image", "cheer up"],
        "params": {
            "breed": {"type": "string",
                      "description": "optional breed (e.g. labrador, husky); omit for any breed"},
        },
        "required": [],
        "build": _dog_build,
        "render": _dog_render,
        "timeout": 15,
    },
    {
        "name": "advice",
        "description": (
            "Return a random short piece of advice (Advice Slip). A light "
            "one-liner — use when Owner asks for advice, a thought, or "
            "something random to ponder. No key."),
        "category": "fun",
        "always_on": False,
        "tags": ["advice", "wisdom", "random", "quote", "thought", "fun",
                 "life tip"],
        "params": {},
        "required": [],
        "build": _advice_build,
        "render": _advice_render,
        "timeout": 15,
    },
    {
        "name": "joke",
        "description": (
            "Tell a random joke — programming, general, or knock-knock if "
            "Owner specifies a type. Use when Owner asks for a joke, wants a "
            "laugh, or is bored. No key."),
        "category": "fun",
        "always_on": False,
        "tags": ["joke", "funny", "humor", "laugh", "programming joke",
                 "knock knock", "fun", "cheer up"],
        "params": {
            "type": {"type": "string", "enum": ["programming", "general", "knock-knock"],
                     "description": "optional joke type; omit for any"},
        },
        "required": [],
        "build": _joke_build,
        "render": _joke_render,
        "timeout": 15,
    },
    {
        "name": "hn",
        "description": (
            "Show top Hacker News stories (front page) or search HN for a "
            "query — title, points, author, and link. Use when Owner asks "
            "what's trending in tech, 'tech news kya hai', or wants HN "
            "discussion on a topic. No key."),
        "category": "news",
        "always_on": False,
        "tags": ["hackernews", "hacker news", "hn", "tech news", "startup",
                 "programming news", "trending", "ycombinator"],
        "params": {
            "query": {"type": "string",
                      "description": "optional search query; omit for front page"},
            "limit": {"type": "integer", "default": 5,
                      "description": "how many stories (max 10)"},
        },
        "required": [],
        "build": _hn_build,
        "render": _hn_render,
        "timeout": 15,
    },

    {
        "name": "holidays",
        "description": (
            "Public holidays for a country (default India). Lists the year's "
            "holidays, or with next=true the upcoming holidays from today. Use "
            "for 'is today a holiday', 'next long weekend', 'chutti kab hai'. "
            "Source nager.at, no key."),
        "category": "calendar",
        "always_on": False,
        "tags": ["holiday", "chutti", "long weekend", "calendar", "india",
                 "public holiday", "vacation", "bank holiday"],
        "params": {
            "country": {"type": "string", "default": "IN",
                        "description": "ISO country code (IN, US, GB…)"},
            "year": {"type": "integer", "description": "year (omit for current)"},
            "next": {"type": "boolean", "default": False,
                     "description": "true = upcoming holidays from today"},
        },
        "required": [],
        "build": _holidays_build,
        "render": _holidays_render,
        "timeout": 15,
    },
    {
        "name": "sunrise",
        "description": (
            "Sunrise, sunset, solar noon and daylight window for a city or "
            "'lat,lon' (default City). Pairs with weather for a morning "
            "briefing. Source sunrisesunset.io, no key."),
        "category": "weather",
        "always_on": False,
        "tags": ["sunrise", "sunset", "sun", "daylight", "dawn", "dusk",
                 "solar noon", "first light"],
        "params": {
            "location": {"type": "string", "default": "City",
                         "description": "city name or 'lat,lon'"},
        },
        "required": [],
        "build": _sunrise_build,
        "render": _sunrise_render,
        "timeout": 15,
    },
    {
        "name": "define",
        "description": (
            "Look up an English word's definition, part of speech, example "
            "and synonyms. Use for 'define X', 'meaning of X', 'synonym for "
            "X', 'spelling of X'. Source dictionaryapi.dev, no key."),
        "category": "reference",
        "always_on": False,
        "tags": ["define", "definition", "dictionary", "meaning", "synonym",
                 "word", "spelling", "vocabulary", "english"],
        "params": {
            "word": {"type": "string", "description": "a single English word"},
        },
        "required": ["word"],
        "build": _define_build,
        "render": _define_render,
        "timeout": 12,
    },
    {
        "name": "pincode",
        "description": (
            "Look up an Indian pincode -> post offices, or a place name -> its "
            "pincode(s). Use for 'pincode of Sector 14 City', 'which area "
            "is 122001'. Source postalpincode.in, no key, India only."),
        "category": "reference",
        "always_on": False,
        "tags": ["pincode", "pin", "zip", "post office", "india", "area",
                 "address", "postal", "city"],
        "params": {
            "pin": {"type": "string", "description": "numeric 6-digit pincode"},
            "place": {"type": "string", "description": "place/office name to search"},
        },
        "required": [],
        "build": _pincode_build,
        "render": _pincode_render,
        "timeout": 12,
    },
    {
        "name": "india_mf",
        "description": (
            "Indian mutual fund lookup: search schemes by name, or get the "
            "latest NAV by scheme code. Use for 'NAV of Parag Parikh Flexi "
            "Cap', 'mutual fund X ka latest nav'. Source mfapi.in, no key, "
            "India only."),
        "category": "finance",
        "always_on": False,
        "tags": ["mutual fund", "nav", "sip", "india", "finance", "mf",
                 "investment", "scheme", "mfapi"],
        "params": {
            "query": {"type": "string", "description": "scheme name to search"},
            "scheme": {"type": "string", "description": "numeric scheme code (from a search)"},
        },
        "required": [],
        "build": _india_mf_build,
        "render": _india_mf_render,
        "timeout": 25,
    },
    {
        "name": "scrape",
        "description": (
            "Extract the title, description, author and preview image from "
            "any web page by URL. Use for 'what's on this site', 'get the "
            "title of <url>', 'summarize this link'. Source microlink.io, no "
            "key. For deep reading use web_fetch instead."),
        "category": "reference",
        "always_on": False,
        "tags": ["scrape", "extract", "title", "meta", "preview", "link",
                 "url", "opengraph", "summarize page", "what is on this site"],
        "params": {
            "url": {"type": "string", "description": "page URL"},
        },
        "required": ["url"],
        "build": _scrape_build,
        "render": _scrape_render,
        "timeout": 20,
    },
    {
        "name": "jobs_remote",
        "description": (
            "Remote / Europe-focused tech job board (Arbeitnow). Returns "
            "recent remote jobs, optional client-side filter by query. Use "
            "for 'remote dev jobs', 'work from anywhere', 'remote Europe "
            "jobs'. Different segment from the India job-hunter (Naukri/"
            "Indeed). No key."),
        "category": "jobs",
        "always_on": False,
        "tags": ["jobs", "remote", "work from anywhere", "dev jobs",
                 "europe", "career", "hiring", "arbeitnow"],
        "params": {
            "query": {"type": "string", "description": "optional filter (title/company/tags)"},
            "limit": {"type": "integer", "default": 5, "description": "how many (max 10)"},
            "page": {"type": "integer", "default": 1},
        },
        "required": [],
        "build": _jobs_remote_build,
        "render": _jobs_remote_render,
        "timeout": 20,
    },
    {
        "name": "screenshot",
        "description": (
            "Take a screenshot of any web page by URL and return the image "
            "link (Telegram shows it inline as a preview). Use for 'screenshot "
            "this site', 'how does <url> look', 'dikhao ye site'. Source "
            "thum.io, no key."),
        "category": "reference",
        "always_on": False,
        "tags": ["screenshot", "capture", "web page", "image", "preview",
                 "how does it look", "site", "thum"],
        "params": {
            "url": {"type": "string", "description": "page URL to capture"},
        },
        "required": ["url"],
        "build": _screenshot_build,
        "render": _screenshot_render,
        "timeout": 30,
    },
    {
        "name": "news_api",
        "description": (
            "Top news headlines by country (default India) and optional "
            "category, via NewsAPI.org. REQUIRES NEWS_API_KEY in .agent_env "
            "(free tier). Use for 'aaj ki news', 'top headlines India', "
            "'technology news'. For AI/ML research news use deep_research."),
        "category": "news",
        "always_on": False,
        "tags": ["news", "headlines", "india", "breaking", "current events",
                 "aaj ki news", "samachar", "newsapi"],
        "params": {
            "country": {"type": "string", "default": "in", "description": "ISO country code"},
            "category": {"type": "string",
                         "description": "business/entertainment/general/health/science/sports/technology"},
            "query": {"type": "string", "description": "optional keyword filter"},
            "limit": {"type": "integer", "default": 5, "description": "how many (max 10)"},
        },
        "required": [],
        "build": _news_api_build,
        "render": _news_api_render,
        "timeout": 15,
    },
{
    "name": "country",
    "description": "Country facts (capital, region, income group, ISO code, coordinates) from the World Bank. Args: country=<name or 2-letter ISO code>, e.g. country=IN or country=japan.",
    "category": "reference",
    "always_on": True,
    "tags": ["country", "capital", "region", "world", "geography"],
    "params": {"country": "country name or ISO2 code"},
    "required": [],
    "build": _country_build,
    "render": _country_render,
    "timeout": 15,
},
{
    "name": "animenewsnetwork",
    "description": "Search the Anime News Network encyclopedia for an anime or manga by name (returns type + plot summary). Args: name=<title>, kind=<anime|manga> (default anime).",
    "category": "anime",
    "always_on": False,
    "tags": ["anime", "manga", "encyclopedia", "reference", "ann"],
    "params": {"name": "title to search", "kind": "anime or manga (default anime)"},
    "required": ["name"],
    "build": _ann_build,
    "render": _ann_render,
    "timeout": 15,
},
{
    "name": "nekosbest",
    "description": "SFW anime art from nekos.best (neko/waifu/kitsune + action GIFs: hug, cuddle, kiss, pat, wave, dance). Returns image URL(s) Zara can send. Args: category=<neko|waifu|kitsune|hug|cuddle|kiss|pat|wave|dance|...> (default neko), amount=<1-20> (default 1).",
    "category": "anime",
    "always_on": False,
    "tags": ["anime", "image", "neko", "waifu", "fun"],
    "params": {"category": "neko|waifu|kitsune|hug|cuddle|kiss|pat|... (default neko)", "amount": "1-20 (default 1)"},
    "required": [],
    "build": _nekosbest_build,
    "render": _nekosbest_render,
    "timeout": 15,
},
]

# required keys every spec must have
_SPEC_KEYS = {"name", "description", "params", "build", "render"}


def build_skill(spec: dict) -> tuple[Callable[..., Any], dict]:
    """Validate a spec and return (fn, parameters_schema) for Skill(...)."""
    missing = _SPEC_KEYS - set(spec)
    if missing:
        raise ValueError(f"spec {spec.get('name','?')!r} missing keys: {missing}")
    if not callable(spec["build"]) or not callable(spec["render"]):
        raise ValueError(f"spec {spec.get('name','?')!r}: build/render must be callables")
    timeout = int(spec.get("timeout", 15))
    render = spec["render"]
    build = spec["build"]
    name = spec["name"]
    schema = {"properties": spec["params"], "required": spec.get("required", [])}
    # HTTP codes that are usually transient (rate-limit / upstream timeout).
    # Jikan's public API in particular 504s and 429s often enough that one
    # retry with backoff turns a flaky tool into a reliable one. A spec can
    # opt out with retry_on=None or retry_max=0.
    retry_on = set(spec.get("retry_on", (429, 503, 504)))
    retry_max = int(spec.get("retry_max", 1))
    retry_backoff = float(spec.get("retry_backoff", 1.5))

    def fn(args, *, ctx=None):
        try:
            method, url, params, headers, body, files, extra = build(args or {})
        except ValueError as e:
            return f"❌ {name}: {e}"
        except Exception as e:  # build blew up unexpectedly
            logger.warning("free_api:%s build error: %s", name, e)
            return f"❌ {name} request failed: {e}"

        def _do():
            if method.upper() == "GET":
                return requests.get(url, params=params, headers=headers,
                                    timeout=timeout)
            elif method.upper() == "POST":
                if files:  # multipart (e.g. trace.moe image upload)
                    return requests.post(url, params=params, headers=headers,
                                         data=body, files=files, timeout=timeout)
                if spec.get("form"):  # form-encoded body (e.g. CleanURI)
                    return requests.post(url, params=params, headers=headers,
                                         data=body, timeout=timeout)
                return requests.post(url, params=params, headers=headers,
                                     json=body, timeout=timeout)
            raise ValueError(f"unsupported method {method}")

        import time as _t
        r = None
        for attempt in range(retry_max + 1):
            try:
                r = _do()
            except requests.RequestException as e:
                # network errors are also often transient — retry if budget left
                if attempt < retry_max:
                    _t.sleep(retry_backoff)
                    continue
                return f"❌ {name} request failed: {e}"
            if r.status_code in retry_on and attempt < retry_max:
                logger.info("free_api:%s HTTP %s, retrying (%d/%d)",
                            name, r.status_code, attempt + 1, retry_max)
                _t.sleep(retry_backoff)
                continue
            break
        if files:
            for f in files.values():
                try:
                    f.close()
                except Exception:
                    pass
        if r is None:
            return f"❌ {name} request failed: no response"
        if r.status_code != 200:
            return f"❌ {name} HTTP {r.status_code}"
        try:
            payload = r.json()
        except ValueError:
            payload = r.text
        # stash build's extra (resolved place / kind / barcode / query) for
        # the renderer. renderers read it via args.get("_extra", ...).
        if isinstance(args, dict):
            args["_extra"] = extra
        try:
            out = render(payload, args or {})
        except Exception as e:
            logger.warning("free_api:%s render error: %s", name, e)
            return f"❌ {name} response parse failed: {e}"
        if not isinstance(out, str) or not out.strip():
            return f"❌ {name}: empty result"
        return out

    fn.__name__ = f"{name}_fn"
    return fn, schema


def selfcheck() -> dict:
    """Validate every spec is well-formed and build_skill works. No network."""
    out = {"specs": len(SPECS), "ok": [], "bad": []}
    for spec in SPECS:
        try:
            fn, schema = build_skill(spec)
            assert callable(fn), "fn not callable"
            assert "properties" in schema, "schema missing properties"
            out["ok"].append(spec["name"])
        except Exception as e:
            out["bad"].append((spec.get("name", "?"), str(e)))
    return out