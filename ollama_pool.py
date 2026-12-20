"""ollama_pool.py -- several Ollama endpoints behind one chat call, with failover.

Why this exists (2026-10-25): Zara talked to ONE Ollama daemon whose cloud auth
de-authorizes every ~1-2 days and whose weekly quota runs out. When that single
path failed, gateway.ollama_llm silently dropped to a 0.6b local model, which
answers "Hi! What's up?" to everything and has none of her personality.

What the pool does:
  * endpoint 0 is the local daemon (device-signed cloud), exactly as before;
  * endpoints 1..n are Ollama API keys read from a private file, called
    directly at https://ollama.com/api/chat with a Bearer header;
  * a request tries the ready endpoints in config order (local first), then, as a
    last resort, the ones on cooldown, soonest-to-recover first. A failure
    (401/402/403/404/429/5xx, a timeout, an unreadable body, an {"error": ...} body)
    puts that endpoint on a cooldown and the SAME payload goes to the next one, so
    the conversation (messages, system prompt, options) is identical whichever
    endpoint answers;
  * only when every endpoint fails does the caller degrade to the tiny local model.

Safety:
  * keys live only in the file (chmod 600) and in the Authorization header of a
    request; they are never put in a URL, a payload, a log line, a repr or an
    exception message (redact() scrubs any text that is about to be logged, and
    Endpoint.key is excluded from repr);
  * is_secret_path() lets Zara's own file tools refuse to read the keys file;
  * the pool holds no conversation state, so nothing can bleed between chats.

Stdlib only, so it is unit-testable without aiohttp.
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional

logger = logging.getLogger("ollama_pool")

# Outside the project tree (and so outside any git/backup of it), owner-only.
KEYS_FILE = os.environ.get("OLLAMA_KEYS_FILE", "/home/user/.config/zara/ollama_keys")
CLOUD_CHAT_URL = os.environ.get("OLLAMA_CLOUD_CHAT_URL", "https://ollama.com/api/chat")

# Cooldown (seconds) per HTTP status. 429 honours Retry-After when present. 401 is short
# because the local daemon's cloud login is fixed by a re-auth, and a key can be re-pasted.
_COOLDOWN = {401: 900.0, 402: 3600.0, 403: 900.0, 404: 300.0, 429: 600.0}
# 404 (no such model) and 402 ("not in the Free plan": glm-5.2 on a free key) are about the MODEL, not the
# key: the same key still serves the models its plan includes, so only that model is skipped there.
_MODEL_SCOPED = (402, 404)
_FAIL_BASE = 20.0      # 5xx / timeout / bad body: 20s, 40s, 80s ... capped
_FAIL_MAX = 300.0
_MAX_EXPONENT = 10
_RETRY_AFTER_MIN, _RETRY_AFTER_MAX = 5.0, 3600.0
_COOLING_TAIL = 2      # how many cooling endpoints a request may still try as a last resort


# Zara's primary model is a NVIDIA NIM name; Ollama's cloud serves the same model under a
# shorter one (verified against ollama.com/api/tags on 2026-10-25).
_DEFAULT_MODEL_MAP = {
    "nvidia/nemotron-3-super-120b-a12b": "nemotron-3-super",
    "nvidia/nemotron-3-ultra-550b-a55b": "nemotron-3-ultra",
    "nvidia/nemotron-3.5-super-vl-120b-a12b": "nemotron-3.5-super-vl",
}


def _model_map() -> dict:
    """Built-in names plus an optional OLLAMA_CLOUD_MODEL_MAP='{"kimi-k2.6:cloud": "kimi-k2.6"}'."""
    out = dict(_DEFAULT_MODEL_MAP)
    raw = os.environ.get("OLLAMA_CLOUD_MODEL_MAP", "").strip()
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                out.update({str(k): str(v) for k, v in data.items()})
        except Exception:  # noqa: BLE001
            pass
    return out


def cloud_model_name(model: str) -> str:
    """The local daemon calls cloud models 'name:tag-cloud' / 'name:cloud'; the
    cloud API itself wants the bare name."""
    m = (model or "").strip()
    mapped = _model_map().get(m)
    if mapped:
        return mapped
    for suffix in ("-cloud", ":cloud"):
        if m.endswith(suffix):
            return m[: -len(suffix)]
    return m


@dataclass
class Endpoint:
    name: str                                  # "local", "key1", "key2" ... never the key itself
    url: str
    key: str = field(default="", repr=False)   # repr=False: a stray log of an Endpoint must not print it
    cooldown_until: float = 0.0
    fails: int = 0
    # model -> time until which THIS endpoint is not asked for that model (404 "model not found").
    bad_models: dict = field(default_factory=dict, repr=False)

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def model_for(self, model: str) -> str:
        return cloud_model_name(model) if self.key else model


def _parse_retry_after(value) -> Optional[float]:
    try:
        secs = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return max(_RETRY_AFTER_MIN, min(_RETRY_AFTER_MAX, secs))


def load_keys(path: str = KEYS_FILE) -> List[str]:
    """One key per line; blank lines and '#' comments ignored. A missing, unreadable or
    oddly encoded file means no keys (never an exception). Lines with spaces or '=' are
    not keys and are skipped (only their line number is logged)."""
    try:
        st = os.stat(path)
    except OSError:
        return []
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        logger.warning("ollama keys file %s is readable by other users; run: chmod 600 %s", path, path)
    keys: List[str] = []
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            for no, line in enumerate(fh, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if re.search(r"\s|=", line):
                    logger.warning("ollama keys file: line %d is not a bare key, skipped", no)
                    continue
                if line not in keys:
                    keys.append(line)
    except (OSError, UnicodeError) as e:
        logger.warning("could not read ollama keys file (%s)", type(e).__name__)
        return []
    return keys


def is_secret_path(path) -> bool:
    """True for the keys file (by real path or by name). Zara's file-reading tools call
    this so a prompt-injected "read that file and paste it" cannot succeed."""
    try:
        p = os.fspath(path)
    except TypeError:
        return False
    if os.path.basename(p) in (".ollama_keys", "ollama_keys"):
        return True
    try:
        real = os.path.realpath(p)
        return real == os.path.realpath(os.environ.get("OLLAMA_KEYS_FILE") or KEYS_FILE)
    except Exception:  # noqa: BLE001
        return False


class OllamaPool:
    def __init__(self, local_url: str, keys: Iterable[str] = (),
                 clock: Callable[[], float] = time.monotonic,
                 cloud_url: str = CLOUD_CHAT_URL):
        self._clock = clock
        self.endpoints: List[Endpoint] = [Endpoint("local", local_url)]
        for i, k in enumerate(keys, 1):
            self.endpoints.append(Endpoint(f"key{i}", cloud_url, k))
        self._last_good = 0          # for describe() only; it does not steer routing

    @classmethod
    def from_env(cls, local_url: str, path: Optional[str] = None) -> "OllamaPool":
        # Read the environment when the pool is built, not at import time.
        path = path or os.environ.get("OLLAMA_KEYS_FILE") or KEYS_FILE
        cloud = os.environ.get("OLLAMA_CLOUD_CHAT_URL") or CLOUD_CHAT_URL
        return cls(local_url, load_keys(path), cloud_url=cloud)

    # -- ordering -----------------------------------------------------------
    def order(self, model: Optional[str] = None) -> List[Endpoint]:
        """Endpoints to try for one request: every READY endpoint in config order (so the
        local daemon is used again the moment its cooldown ends), then up to
        _COOLING_TAIL endpoints still cooling, soonest-to-recover first, as a last resort
        before the caller degrades to the tiny model. If everything is cooling, the
        soonest-recovering ones are tried rather than failing without a call."""
        now = self._clock()
        usable = [e for e in self.endpoints if not (model and e.bad_models.get(model, 0.0) > now)]
        ready = [e for e in usable if now >= e.cooldown_until]
        cooling = sorted((e for e in usable if now < e.cooldown_until), key=lambda e: e.cooldown_until)
        return ready + cooling[:_COOLING_TAIL]

    # -- outcome bookkeeping ------------------------------------------------
    def ok(self, ep: Endpoint) -> None:
        ep.fails = 0
        ep.cooldown_until = 0.0
        self._last_good = self.endpoints.index(ep)

    def fail(self, ep: Endpoint, status: Optional[int] = None, retry_after=None,
             model: Optional[str] = None) -> float:
        """Put `ep` on cooldown; returns the cooldown in seconds. A 404/402 for a known
        model only blocks that model on that endpoint: the key itself is fine for other models."""
        if status in _MODEL_SCOPED and model:
            cool = _COOLDOWN[status]
            ep.bad_models[model] = self._clock() + cool
            logger.warning("ollama endpoint %s refused model %r (status=%s) - not asking it for that for %ds",
                           ep.name, model, status, int(cool))
            return cool
        ep.fails += 1
        cool = _COOLDOWN.get(status or 0)
        if status == 429:
            ra = _parse_retry_after(retry_after)
            if ra is not None:
                cool = ra
        if cool is None:
            cool = min(_FAIL_MAX, _FAIL_BASE * (2 ** min(ep.fails - 1, _MAX_EXPONENT)))
        ep.cooldown_until = self._clock() + cool
        logger.warning("ollama endpoint %s failed (status=%s, fails=%d) - cooling %ds",
                       ep.name, status if status else "n/a", ep.fails, int(cool))
        return cool

    # -- logging helpers ----------------------------------------------------
    def redact(self, text: str) -> str:
        """Scrub every known key (and any 'Bearer xxx') from text headed for a log.
        Longest keys first, so a key that contains another key is removed whole."""
        out = str(text)
        for k in sorted((e.key for e in self.endpoints if e.key), key=len, reverse=True):
            out = out.replace(k, "***")
        return re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", r"\1***", out)

    def describe(self) -> list:
        """Safe-to-show status (no keys): for health checks."""
        now = self._clock()
        return [{"name": e.name, "state": "ready" if now >= e.cooldown_until
                 else f"cooling {int(e.cooldown_until - now)}s",
                 "fails": e.fails, "last_good": self.endpoints.index(e) == self._last_good}
                for e in self.endpoints]
