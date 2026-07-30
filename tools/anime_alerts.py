"""tools/anime_alerts.py — tell Owner when a new episode actually drops.

`anime_airing` already answers "when is the next episode", but only if he
thinks to ask. This is the push side: he subscribes once, and the cron tick
pings him when an episode goes from upcoming to aired.

Detection is by AniList's `nextAiringEpisode.episode`, which is the number of
the episode that has NOT aired yet. When that counter moves from N to N+1, it
is episode N that just landed. That is a *transition*, not a timestamp
comparison, so it survives the Pi being asleep, a slow poll, and AniList
shifting a schedule — all of which a "did airingAt pass?" check gets wrong.

First poll after subscribing never notifies: it records where the counter is.
Otherwise subscribing to a mid-season show would immediately claim the last
episode "just dropped".
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_MAX_TRACKED = 40


def _path() -> Path:
    base = os.environ.get("AGENT_DATA_DIR") or "/tmp"
    return Path(base) / "anime_alerts.json"


def _load() -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except Exception as e:  # noqa: BLE001
        logger.warning("anime_alerts: unreadable store (%s); starting empty", e)
        return []


def _save(rows: list[dict]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)  # atomic: a half-written store would lose every subscription


def _media(title: str) -> dict | None:
    from tools.anime_tools import _search
    found = _search(title, 1)
    return found[0] if found else None


def _fmt_countdown(secs: int) -> str:
    from tools.anime_tools import _countdown
    return _countdown(secs)


# ---------------------------------------------------------------------------
# skills
# ---------------------------------------------------------------------------
async def anime_alert_fn(args, *, ctx=None):
    """action: add | remove | list"""
    action = (args.get("action") or "add").strip().lower()
    title = (args.get("title") or "").strip()
    rows = _load()

    if action == "list":
        if not rows:
            return "koi anime alert set nahi hai abhi"
        out = ["🔔 episode alerts:"]
        for r in rows:
            nxt = r.get("next_ep")
            out.append(f"• {r['name']}" + (f" — waiting for ep {nxt}" if nxt else ""))
        return "\n".join(out)

    if not title:
        return "❌ kaunsa anime? title chahiye"

    if action in ("remove", "delete", "off", "stop"):
        keep = [r for r in rows if title.lower() not in r["name"].lower()]
        if len(keep) == len(rows):
            return f"❌ {title!r} alerts mein hai hi nahi"
        _save(keep)
        return f"🔕 {title} ke alerts band kar diye"

    if len(rows) >= _MAX_TRACKED:
        return (f"❌ already tracking {_MAX_TRACKED} shows — kuch remove karo pehle")

    try:
        m = await asyncio.to_thread(_media, title)
    except Exception as e:  # noqa: BLE001
        return f"❌ lookup fail hua: {e}"
    if not m:
        return f"❌ {title!r} naam ka koi anime nahi mila"

    from tools.anime_tools import _title as _t
    name = _t(m)
    if any(r["id"] == m["id"] for r in rows):
        return f"🔔 {name} pehle se track ho raha hai"

    nxt = (m.get("nextAiringEpisode") or {})
    ep = nxt.get("episode")
    status = (m.get("status") or "").replace("_", " ").lower()
    if not ep and status == "finished":
        return f"❌ {name} finish ho chuka hai — alert ka fayda nahi"

    rows.append({
        "id": m["id"], "name": name,
        "next_ep": ep,
        "added_ts": time.time(),
    })
    _save(rows)
    if ep and nxt.get("timeUntilAiring"):
        return (f"🔔 {name} track kar rahi hoon — ep {ep} "
                f"{_fmt_countdown(nxt['timeUntilAiring'])} mein, ping kar dungi")
    return f"🔔 {name} track kar rahi hoon, ep aate hi bata dungi"


# ---------------------------------------------------------------------------
# cron tick
# ---------------------------------------------------------------------------
async def tick_anime_alerts() -> str:
    """Poll tracked shows; ping on the upcoming-episode counter advancing."""
    rows = _load()
    if not rows:
        return "no alerts"

    from cron import reminders as _rem
    client = getattr(_rem, "telethon_client", None)
    from core.config import ALLOWED_CHAT_IDS
    chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None

    fired = 0
    changed = False
    for r in rows:
        try:
            m = await asyncio.to_thread(_media, r["name"])
        except Exception as e:  # noqa: BLE001
            logger.debug("anime_alerts: lookup failed for %s: %s", r["name"], e)
            continue
        if not m:
            continue
        nxt = (m.get("nextAiringEpisode") or {})
        new_ep = nxt.get("episode")
        old_ep = r.get("next_ep")

        # Counter advanced → the episode it used to point at has aired.
        if old_ep and new_ep and new_ep > old_ep:
            aired = new_ep - 1
            r["next_ep"] = new_ep
            changed = True
            if client and chat_id:
                try:
                    msg = f"📺 {r['name']} ep {aired} aa gaya"
                    if nxt.get("timeUntilAiring"):
                        msg += f" — agla {_fmt_countdown(nxt['timeUntilAiring'])} mein"
                    await client.send_message(int(chat_id), msg)
                    fired += 1
                except Exception as e:  # noqa: BLE001
                    # Do NOT keep the advanced counter if the ping never
                    # landed, or he silently misses the episode entirely.
                    r["next_ep"] = old_ep
                    logger.warning("anime_alerts: send failed for %s: %s",
                                   r["name"], e)
        elif old_ep is None and new_ep:
            # It was between seasons when he subscribed; adopt the counter
            # silently rather than announcing an episode from the past.
            r["next_ep"] = new_ep
            changed = True

    if changed:
        _save(rows)
    return f"checked {len(rows)}, pinged {fired}"
