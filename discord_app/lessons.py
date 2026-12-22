"""One-shot model calls and the scheduled German lesson."""

from __future__ import annotations

import asyncio
from core.config import DATA_DIR
from pathlib import Path
from discord_app.state import _clients, logger
from discord_app.messaging import _find_channel, _send


# ── scheduled posts (AI/ML news, daily German) ───────────────────────────────
def _ollama_once(prompt: str) -> str:
    import requests
    from core.config import OLLAMA_URL, MODEL
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL, "stream": False,
            "messages": [{"role": "user", "content": prompt}]}, timeout=120)
        return ((r.json().get("message") or {}).get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("ollama_once failed: %s", e)
        return ""


def _ollama_once_t(prompt: str, temperature: float = 0.8, seed: int = 0) -> str:
    """Like _ollama_once but with sampling options, so daily posts vary."""
    import requests
    from core.config import OLLAMA_URL, MODEL
    opts = {"temperature": temperature}
    if seed:
        opts["seed"] = seed
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL, "stream": False, "options": opts,
            "messages": [{"role": "user", "content": prompt}]}, timeout=120)
        return ((r.json().get("message") or {}).get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("ollama_once_t failed: %s", e)
        return ""


# Daily German rotates categories and remembers what it already taught, so it
# stops repeating the same word every day.
_GERMAN_STATE = Path(DATA_DIR) / "discord_german.json"
_GERMAN_CATEGORIES = [
    ("Vocabulary", "one useful everyday German word (with its article if a noun)"),
    ("Common Phrase", "one practical everyday German phrase"),
    ("Grammar", "one simple German grammar rule"),
    ("Fun Fact", "one interesting fun fact about the German language or culture"),
    ("False Friend", "one German false friend (looks English, means something else)"),
]


def _german_load() -> dict:
    import json
    try:
        return json.loads(_GERMAN_STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"idx": 0, "recent": []}


def _german_save(state: dict) -> None:
    import json
    try:
        _GERMAN_STATE.parent.mkdir(parents=True, exist_ok=True)
        _GERMAN_STATE.write_text(json.dumps(state), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("german state save failed: %s", e)


async def _run_german():
    import random
    state = _german_load()
    idx = int(state.get("idx", 0)) % len(_GERMAN_CATEGORIES)
    name, what = _GERMAN_CATEGORIES[idx]
    recent = state.get("recent", []) or []
    avoid = ("\nDo NOT repeat any of these recently-taught items: "
             + "; ".join(recent) + ".") if recent else ""
    prompt = (
        f"Give a short daily German lesson for an A1 beginner. Today focus: "
        f"{what} (category: {name}). Pick something fresh and less common. "
        f"Include the German item, its English meaning, one example sentence "
        f"(with translation), and a quick memory tip. Friendly and concise. "
        f"Start the reply with the German item on its own line in **bold**.{avoid}")
    tip = await asyncio.get_event_loop().run_in_executor(
        None, _ollama_once_t, prompt, 0.9, random.randint(1, 10_000_000))
    ch = _find_channel(_clients.get("zara"), "german")
    if ch and tip:
        await _send(ch, f"🇩🇪 **Daily German** · {name}\n\n" + tip)
        head = next((ln.strip(" *_#") for ln in tip.splitlines() if ln.strip()), "")
        if head:
            recent.append(head[:80])
        state["recent"] = recent[-30:]
        state["idx"] = (idx + 1) % len(_GERMAN_CATEGORIES)
        _german_save(state)
