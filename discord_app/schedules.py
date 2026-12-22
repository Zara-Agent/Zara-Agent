"""Stored reminders and scheduled-agent entries."""

from __future__ import annotations

from core.config import DATA_DIR, DISCORD_AGENT_MAP
from pathlib import Path
from discord_app.state import _clients, logger


# ── Discord-native reminders (self-contained) ────────────────────────────────
# The shared cron reminder tick runs in the MAIN bot, fires to (dead) Telegram,
# and even drops one-shots when the send fails. So Discord keeps its own store
# + poller and only drops a reminder once it's actually delivered here.
_DR_PATH = Path(DATA_DIR) / "discord_reminders.json"


def _dr_load() -> list:
    import json
    try:
        return json.loads(_DR_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _dr_save(items: list) -> None:
    import json
    try:
        _DR_PATH.parent.mkdir(parents=True, exist_ok=True)
        _DR_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("discord reminders save failed: %s", e)


def _dr_add(channel_id: int, schedule: str, text: str) -> dict:
    import uuid
    from cron.reminders import _parse_oneshot, _compute_next_fire
    schedule = (schedule or "").strip()
    if not (text or "").strip():
        raise ValueError("reminder text is empty")
    oneshot = _parse_oneshot(schedule)        # raises CronError on bad @at
    if oneshot is not None:
        nf, once = oneshot, True
    else:
        nf, once = _compute_next_fire(schedule), False   # validates recurring
    item = {"id": uuid.uuid4().hex[:8], "channel_id": int(channel_id),
            "schedule": schedule, "text": text.strip(),
            "next_fire": nf, "once": once, "enabled": True}
    items = _dr_load()
    items.append(item)
    _dr_save(items)
    return item


async def _dr_tick():
    import time
    items = _dr_load()
    if not items:
        return
    now = time.time()
    changed, drop = False, []
    client = _clients.get("zara")
    for r in items:
        if not r.get("enabled", True) or now < r.get("next_fire", 0):
            continue
        chan = client.get_channel(int(r["channel_id"])) if (
            client and r.get("channel_id")) else None
        if chan is None:
            continue  # channel not reachable yet → retry next tick, don't drop
        try:
            await chan.send(f"⏰ {r.get('text', '')}")
        except Exception:  # noqa: BLE001
            logger.warning("reminder fire failed for %s", r.get("id"))
            continue
        if r.get("once"):
            drop.append(r["id"])
            changed = True
            continue
        try:
            from cron.reminders import _compute_next_fire
            r["next_fire"] = _compute_next_fire(r["schedule"], after=now)
            changed = True
        except Exception:  # noqa: BLE001
            r["enabled"] = False
            changed = True
    if drop:
        items = [r for r in items if r["id"] not in drop]
    if changed:
        _dr_save(items)


# ── Scheduled sub-agent tasks → Discord channels ─────────────────────────────
_SA_PATH = Path(DATA_DIR) / "discord_scheduled_agents.json"


def _sa_load() -> list:
    import json
    try:
        return json.loads(_SA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _sa_save(items: list) -> None:
    import json
    try:
        _SA_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SA_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("scheduled-agents save failed: %s", e)


def _sa_add(channel_id: int, agent: str, task: str, schedule: str) -> dict:
    import uuid
    from cron.reminders import _parse_oneshot, _compute_next_fire
    canonical = DISCORD_AGENT_MAP.get((agent or "").lower(), (agent or "").lower())
    schedule = (schedule or "").strip()
    if not (task or "").strip():
        raise ValueError("task is empty")
    oneshot = _parse_oneshot(schedule)
    if oneshot is not None:
        nf, once = oneshot, True
    else:
        nf, once = _compute_next_fire(schedule), False
    item = {"id": uuid.uuid4().hex[:8], "channel_id": int(channel_id),
            "agent": canonical, "task": task.strip(), "schedule": schedule,
            "next_fire": nf, "once": once, "enabled": True}
    items = _sa_load()
    items.append(item)
    _sa_save(items)
    return item
