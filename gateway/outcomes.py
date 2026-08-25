#!/usr/bin/env python3
"""outcomes — a structured record of what each turn and sub-agent run DID.

Step 1 of zara-healer (docs/superpowers/specs/2026-08-24-zara-healer-design.md).
This module only writes. Nothing reads it yet, and nothing acts on it.

Why it exists. On 2026-08-24 ten production failures were found by hand, and
seven of the eight with a clear signature had NO traceback: Nova's 148-char
permission stall shipped as a briefing, a 93-char stub written by qwen3:0.6b
delivered as status=success, deep_research returning "" on every transport
error, the orchestrator answering from 2024 weights with tools=0. zara-watchdog
was healthy throughout and every `systemctl is-active` said active. Liveness is
not health, and a crash watcher cannot see any of it.

Every fact needed to catch those was already being logged --
`turn chat=… rounds=1 tools=0 dur=32096ms` is a real line from the 21:09 miss.
It was just prose. This makes it machine-readable so a detector can read what
a human had to grep for at 6pm.

DESIGN CONSTRAINTS, all load-bearing:

  * It runs in a hot path (every turn, every sub-agent run). It makes NO
    decisions and does NO network I/O -- it formats a dict and appends a line.
  * It can never raise. A bug in telemetry must never cost Owner a reply, so
    every path is wrapped and failures are debug-logged, not propagated.
  * It is bounded. Root is a 6.9G SD card that hit 194M free the day this was
    written, so the bus lives on /mnt and rotates at a cap.
  * It stores no message text. `work_shaped` is a bool computed here; the
    message never lands. A bus carrying conversation text would be a second,
    unmanaged copy of it.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

#: On /mnt deliberately: root is small and this file only grows.
_DEFAULT_PATH = "/opt/zara-data/zara_outcomes.jsonl"

#: One rotation is kept. The healer consumes the bus continuously, so deep
#: history belongs in git and the logs, not here.
_DEFAULT_MAX_BYTES = 32 * 1024 * 1024


def bus_path() -> Path:
    return Path(os.environ.get("ZARA_OUTCOMES_PATH", _DEFAULT_PATH))


def _max_bytes() -> int:
    try:
        return int(os.environ.get("ZARA_OUTCOMES_MAX_BYTES",
                                  str(_DEFAULT_MAX_BYTES)))
    except (TypeError, ValueError):
        return _DEFAULT_MAX_BYTES


def enabled() -> bool:
    """Read live, not cached at import, so it can be turned off without a
    restart. Every other kill switch here works that way (ZARA_MIDDLEWARE,
    ZARA_SENTINEL, ZARA_MAG_FUSION)."""
    return (os.environ.get("ZARA_OUTCOMES", "1") or "").strip().lower() \
        not in ("0", "false", "no", "off")


def work_shaped(text) -> bool:
    """Is this message a request for real WORK?

    Reuses legacy_guards.WORK_REQUEST_RX rather than inventing a second
    definition that could drift from the delegation guard's. Only the boolean
    is ever stored -- see the module note on message text.
    """
    try:
        if not text:
            return False
        from gateway.legacy_guards import WORK_REQUEST_RX, extract_user_message
        return bool(WORK_REQUEST_RX.search(extract_user_message(str(text))))
    except Exception:                                          # noqa: BLE001
        return False


def _rotate_if_needed(p: Path) -> None:
    try:
        if p.exists() and p.stat().st_size >= _max_bytes():
            # Exactly one generation; replace() is atomic and overwrites, so
            # rotations cannot accumulate and fill the disk we are guarding.
            p.replace(p.with_name(p.name + ".1"))
    except OSError:
        pass


def emit(kind: str, **fields) -> None:
    """Append one outcome record. Never raises, never blocks on a decision.

    `None` values are dropped so absent facts stay absent rather than becoming
    nulls a detector has to special-case; a real 0 or False is kept.
    """
    if not enabled():
        return
    try:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": str(kind)}
        for k, v in fields.items():
            if v is not None:
                rec[k] = v
        # default=str so an unexpected object degrades to its repr instead of
        # raising; the whole call is wrapped anyway, but this keeps the record.
        line = json.dumps(rec, ensure_ascii=False, default=str)
    except Exception:                                          # noqa: BLE001
        logger.debug("outcomes: could not serialise a record", exc_info=True)
        return
    try:
        p = bus_path()
        _rotate_if_needed(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:                                          # noqa: BLE001
        # Telemetry must never cost a reply. Debug, not warning: a full disk
        # would otherwise turn one failure into a log flood.
        logger.debug("outcomes: emit failed", exc_info=True)
