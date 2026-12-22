"""Picture of the day, weather and system stats shown on the dashboard."""

import json
import requests
import subprocess
import time
from zara_server_app.config import (
    DATA_DIR,
    NASA_API_KEY,
    WEATHER_LAT,
    WEATHER_LON,
    logger,
)
from typing import Dict
from zara_server_app.store import _mode_state
from datetime import datetime


_weather_cache: Dict        = {"ts": 0.0, "data": {}}
_apod_cache:    Dict        = {"ts": 0.0, "url": "", "title": "", "date": ""}

# ── NASA APOD (Astronomy Picture of the Day) ──────────────────────────────────

def _fetch_apod() -> Dict:
    """Fetches NASA's Astronomy Picture of the Day. Cached for 6 hours."""
    now = time.time()
    if now - _apod_cache["ts"] < 21600 and _apod_cache["url"]:
        return _apod_cache
    try:
        url = "https://api.nasa.gov/planetary/apod?api_key=" + NASA_API_KEY
        r = requests.get(url, timeout=10)
        data = r.json()
        media_type = data.get("media_type", "")
        img_url = ""
        if media_type == "image":
            # prefer HD if available and reasonable size
            img_url = data.get("hdurl") or data.get("url", "")
        elif media_type == "video":
            # For videos (YouTube), use the thumbnail from the URL if possible
            img_url = data.get("thumbnail_url") or ""
        title = data.get("title", "NASA APOD")
        date  = data.get("date", "")
        _apod_cache["ts"]    = now
        _apod_cache["url"]   = img_url
        _apod_cache["title"] = title
        _apod_cache["date"]  = date
        logger.info(f"NASA APOD fetched: {title} ({date})")
    except Exception as e:
        logger.warning(f"NASA APOD fetch error: {e}")
    return _apod_cache


# ── Weather (Open-Meteo, no key required) ─────────────────────────────────────

_WMO_ICONS = {
    0: "☀️", 1: "🌤️", 2: "⛅", 3: "☁️",
    45: "🌫️", 48: "🌫️",
    51: "🌦️", 53: "🌦️", 55: "🌧️",
    61: "🌧️", 63: "🌧️", 65: "🌧️",
    71: "❄️", 73: "❄️", 75: "❄️",
    80: "🌦️", 81: "🌦️", 82: "⛈️",
    95: "⛈️", 96: "⛈️", 99: "⛈️",
}
_WMO_DESCS = {
    0: "Clear sky", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Icy fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Heavy showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm + hail", 99: "Heavy thunderstorm",
}


def _fetch_weather() -> Dict:
    now = time.time()
    
    # Dynamically resolve coordinates from last known morning location if available
    lat, lon = WEATHER_LAT, WEATHER_LON
    try:
        from pathlib import Path
        import json
        loc_file = Path(DATA_DIR) / "last_known_location.json"
        if loc_file.exists():
            loc_data = json.loads(loc_file.read_text())
            if loc_data.get("lat") and loc_data.get("lon"):
                lat = float(loc_data["lat"])
                lon = float(loc_data["lon"])
    except Exception:
        pass

    # Bypass 15-min cache if location coordinates changed
    cached_lat = _weather_cache.get("lat")
    cached_lon = _weather_cache.get("lon")
    if (now - _weather_cache["ts"] < 900 and 
        _weather_cache["data"] and 
        cached_lat == lat and 
        cached_lon == lon):
        return _weather_cache["data"]
        
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current_weather=true"
            "&hourly=apparent_temperature,precipitation_probability"
            "&timezone=Asia%2FKolkata&forecast_days=1"
        )
        r   = requests.get(url, timeout=8)
        raw = r.json()
        cw  = raw.get("current_weather", {})
        wc  = int(cw.get("weathercode", 0))
        data = {
            "temp":      cw.get("temperature", "?"),
            "windspeed": cw.get("windspeed",   "?"),
            "icon":      _WMO_ICONS.get(wc, "🌡️"),
            "desc":      _WMO_DESCS.get(wc, "Mixed conditions"),
            "code":      wc,
        }
        _weather_cache["ts"]   = now
        _weather_cache["data"] = data
        _weather_cache["lat"]  = lat
        _weather_cache["lon"]  = lon
        return data
    except Exception as e:
        logger.warning(f"Weather fetch error: {e}")
        return _weather_cache.get("data") or {"temp": "?", "icon": "🌡️", "desc": "Unavailable"}


# ── System stats ──────────────────────────────────────────────────────────────

def _get_stats() -> Dict:
    stats: Dict = {}

    # CPU load via /proc/stat delta calculation
    try:
        with open("/proc/stat", "r") as f:
            fields = [float(col) for col in f.readline().strip().split()[1:]]
        idle = fields[3]
        total = sum(fields)
        time.sleep(0.05)
        with open("/proc/stat", "r") as f:
            fields2 = [float(col) for col in f.readline().strip().split()[1:]]
        idle2 = fields2[3]
        total2 = sum(fields2)
        idle_delta = idle2 - idle
        total_delta = total2 - total
        if total_delta > 0:
            cpu_pct = round((1 - idle_delta / total_delta) * 100)
            stats["cpu"] = f"{cpu_pct}%"
            stats["cpu_pct"] = cpu_pct
    except Exception:
        pass

    # Battery via termux-api
    try:
        r = subprocess.run(
            "termux-battery-status", capture_output=True, text=True, timeout=4
        )
        if r.returncode == 0 and r.stdout.strip():
            b = json.loads(r.stdout)
            pct = b.get("percentage", 0)
            stats["battery"]     = f"{pct}% ({b.get('status', '?')})"
            stats["battery_pct"] = pct
    except Exception:
        pass

    # Memory via /proc/meminfo
    try:
        r = subprocess.run(
            "cat /proc/meminfo", shell=True, capture_output=True, text=True, timeout=3
        )
        lines = {}
        for line in r.stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                lines[k.strip()] = v.strip()
        total = int(lines.get("MemTotal", "0 kB").split()[0])
        avail = int(lines.get("MemAvailable", "0 kB").split()[0])
        if total > 0:
            used = total - avail
            pct  = round(used / total * 100)
            stats["memory"]     = f"{used // 1024} / {total // 1024} MB ({pct}%)"
            stats["memory_pct"] = pct
    except Exception:
        pass

    # Storage via df /data/data/com.termux/files/home
    try:
        r = subprocess.run(
            "df -h /data/data/com.termux/files/home | tail -1", shell=True, capture_output=True, text=True, timeout=4
        )
        parts = r.stdout.split()
        if len(parts) >= 5:
            stats["storage"] = f"{parts[2]} / {parts[1]} ({parts[4]} used)"
            try:
                stats["storage_pct"] = int(parts[4].replace("%", ""))
            except Exception:
                stats["storage_pct"] = 0
    except Exception:
        pass

    # Ollama LLM Service check
    try:
        from core.config import OLLAMA_URL
        # Quick health ping
        base_url = OLLAMA_URL.replace("/api/chat", "")
        r = requests.get(base_url, timeout=1.5)
        if r.status_code == 200:
            stats["ollama"] = "Online"
            stats["ollama_ok"] = True
        else:
            stats["ollama"] = "Offline"
            stats["ollama_ok"] = False
    except Exception:
        stats["ollama"] = "Offline"
        stats["ollama_ok"] = False

    # Uptime
    try:
        r = subprocess.run("uptime -p", capture_output=True, text=True, timeout=3)
        if r.stdout.strip():
            stats["uptime"] = r.stdout.strip()
    except Exception:
        pass

    stats["mode"] = _mode_state.get("mode", "friday")
    try:
        import core.config as config
        stats["voice"] = "ON" if config.VOICE_REPLY else "OFF"
    except Exception:
        stats["voice"] = "OFF"
    # NASA APOD
    try:
        apod = _fetch_apod()
        if apod.get("url"):
            stats["apod_url"]   = apod["url"]
            stats["apod_title"] = apod.get("title", "")
            stats["apod_date"]  = apod.get("date", "")
    except Exception:
        pass
    stats["time"] = datetime.now().strftime("%H:%M:%S")
    return stats
