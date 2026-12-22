"""Telegram reachability and service health watchers."""

from __future__ import annotations

import asyncio
from discord_app.state import _clients
from discord_app.messaging import _find_channel, _send


# ── Telegram comeback watcher ────────────────────────────────────────────────
_tg_state = {"reachable": None, "global_outage": False}


async def _tg_watch():
    import socket

    def probe(host):
        try:
            s = socket.create_connection((host, 443), timeout=6)
            s.close()
            return True
        except Exception:
            return False

    loop = asyncio.get_event_loop()
    ok = await loop.run_in_executor(None, probe, "149.154.167.51")  # Telegram DC4
    prev = _tg_state["reachable"]
    _tg_state["reachable"] = ok
    if not ok:
        # Telegram is down. Is the rest of the internet down too? A raw-IP TCP
        # connect to Cloudflare (no DNS) tells us if this is a whole-Pi network
        # outage vs. a Telegram-specific block. If the whole net is gone, this is
        # NOT the India ban — remember that so we stay quiet when it recovers.
        net = await loop.run_in_executor(None, probe, "1.1.1.1")
        if not net:
            _tg_state["global_outage"] = True
        return
    if prev is False:
        if _tg_state["global_outage"]:
            # Telegram came back together with the rest of the Pi's network:
            # a local outage recovering, not the ban lifting. Don't announce.
            _tg_state["global_outage"] = False
            return
        ch = _find_channel(_clients.get("zara"), "general")
        if ch:
            await _send(ch, "📡 Telegram looks reachable again — the ban may "
                            "have lifted. Your Telegram Zara should reconnect.")
    _tg_state["global_outage"] = False


# ── Health watcher → #status (down/recover alerts) ───────────────────────────
_health_state: dict = {}


async def _health_check():
    """Probe the stack; post to #status only on a state CHANGE (down/recover).
    First run seeds silently. Discord itself is obviously up (we're running)."""
    import subprocess
    import requests
    loop = asyncio.get_event_loop()

    def probe():
        def p(pat, exact=False):
            try:
                cmd = ["pgrep", "-x", pat] if exact else ["pgrep", "-f", pat]
                return subprocess.run(cmd, capture_output=True, timeout=5).returncode == 0
            except Exception:
                return False

        def http(url):
            try:
                return requests.get(url, timeout=5).status_code == 200
            except Exception:
                return False
        return {
            "ollama": http("http://localhost:11434/api/tags"),
            "main bot": p("[p]ython3 -u main_v2"),
            "cloudflared": p("cloudflared", exact=True),
            "PWA": http("http://localhost:8090/ping"),
        }

    st = await loop.run_in_executor(None, probe)
    msgs = []
    for svc, up in st.items():
        prev = _health_state.get(svc)
        _health_state[svc] = up
        if prev is None:
            continue  # seed on first run
        if prev and not up:
            msgs.append(f"⚠️ **{svc}** went DOWN")
        elif not prev and up:
            msgs.append(f"✅ **{svc}** recovered")
    if msgs:
        ch = _find_channel(_clients.get("zara"), "status")
        if ch:
            for m in msgs:
                await _send(ch, m)
