#!/usr/bin/env python3
"""
nim_shim — an Ollama-protocol facade in front of NVIDIA NIM, with
bidirectional failover.

Zara reaches her LLM through ``core.config.OLLAMA_URL`` (".../api/chat").
That single value is dereferenced in 156 places across this codebase, and
not all of them are chat: callers routinely rewrite it into ``/api/tags``
(health probes), ``/api/generate`` (memory consolidation) and ``/api/embed``
(the semantic index). Rewriting every call site to speak OpenAI would be a
huge diff with a near-certain missed path — and a missed path here does not
crash, it quietly keeps talking to the old backend. That is the silent-
failure shape this codebase has been bitten by repeatedly.

So instead we put one seam in front of everything:

    OLLAMA_URL=http://localhost:11435/api/chat

  POST /api/chat   → routed to NIM or Ollama, with failover to the other
  everything else  → proxied verbatim to the real Ollama on :11434

Embeddings, health checks and /api/generate therefore keep working exactly
as before, against real local Ollama. Only chat is routed.

ROUTING is decided by the model name alone, which keeps it obvious:
  * a name containing "/"   → NIM       (e.g. nvidia/nemotron-3-super-...)
  * anything else           → Ollama    (e.g. kimi-k2.7-code:cloud)
So a role moves between backends purely by changing its env var — no code
change, no restart of anything but this shim.

FAILOVER is bidirectional and symmetric: every production role has a
partner on the other backend (see _PAIRS). If the primary errors, times
out, or is unreachable, the request is retried once on the partner and the
answer is labelled with the model that actually produced it. If both die,
we return an error — never an empty success.

Kill switches, in increasing order of bluntness:
  NIM_FAILOVER=0           disable failover; a dead primary is just an error
  NIM_SHIM_PASSTHROUGH=1   chat also proxies to Ollama (shim becomes a no-op)
  OLLAMA_URL back to :11434 in .agent_env, restart the bot (shim bypassed)

Error philosophy: never invent a successful-looking empty reply. An
exhausted request is returned as a real status plus an ``{"error": ...}``
body, which is precisely what ``gateway.ollama_llm`` already detects in
order to degrade to the local fallback model.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import weakref
import re
import time
from typing import Any

import aiohttp
from aiohttp import web

LOG = logging.getLogger("nim_shim")

NIM_BASE = os.environ.get(
    "NIM_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NIM_CHAT_URL = NIM_BASE + "/chat/completions"
NIM_API_KEY = os.environ.get("NVIDIA_API_KEY", "").strip()

OLLAMA_UPSTREAM = os.environ.get(
    "NIM_SHIM_OLLAMA", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = OLLAMA_UPSTREAM + "/api/chat"

LISTEN_HOST = os.environ.get("NIM_SHIM_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("NIM_SHIM_PORT", "11435"))

PASSTHROUGH = os.environ.get("NIM_SHIM_PASSTHROUGH", "0") == "1"
DISABLE_THINKING = os.environ.get("NIM_DISABLE_THINKING", "1") == "1"
FAILOVER = os.environ.get("NIM_FAILOVER", "1") == "1"
REQ_TIMEOUT = int(os.environ.get("NIM_SHIM_TIMEOUT", "300"))
# Failover should trip well before the primary's full timeout, otherwise a
# hung backend costs REQ_TIMEOUT *before* the retry even starts and the user
# has already given up. Measured: healthy NIM replies in <1s at small prompt,
# ~18s at her real ~21k-token prompt.
PRIMARY_TIMEOUT = int(os.environ.get("NIM_PRIMARY_TIMEOUT", "75"))
# A ladder of four rungs multiplies that wait by four: three hung model calls
# at PRIMARY_TIMEOUT plus a final one allowed the full REQ_TIMEOUT is 525s of
# a user staring at nothing. The walk is bounded in total instead, so a
# longer ladder buys resilience without buying latency. Whichever comes
# first — the per-attempt budget or this one — stops the walk.
TOTAL_BUDGET = float(os.environ.get("NIM_TOTAL_BUDGET", "150"))


# ---------------------------------------------------------------------------
# Backend pairing
# ---------------------------------------------------------------------------
# One row per production role: (NIM model, Ollama model). Failover walks the
# row in whichever direction the primary died, so every agent has a lifeboat
# on the other backend and neither backend is a single point of failure.
#
# Derived from a live entitlement probe on 2026-08-16 — NIM's public
# /v1/models catalogue is NOT an entitlement list and happily advertises
# models that 404 for this account. Verified callable and fast:
#   nemotron-3-super-120b   576ms      nemotron-3-ultra-550b   745ms
#   nemotron-nano-12b-v2-vl 598ms
# Verified NOT usable, do not reintroduce without re-probing:
#   moonshotai/kimi-k2.6      404 not entitled
# Verified USABLE 2026-08-23:
#   moonshotai/kimi-k3        entitled; tool-calls correctly.
#     CAUTION it is a THINKING model: with thinking ON it emits
#     proper tool_calls, with think:false it emits ZERO tool calls
#     and FABRICATES (claimed a web search it never ran, dated it
#     Feb 2026). Safe via anthropic_shim (:11436), which does not
#     touch the think flag. NOT safe via gateway.ollama_llm, which
#     hardcodes think:false.
#   openai/gpt-oss-120b       timeout
#   deepseek-v4-flash         timeout
#   mistralai/codestral-22b   404 not entitled
#   qwen/qwen3-next-80b       410 end-of-life 2026-07-27
#   z-ai/glm-5.2              200 but ~59s — unusable in a chat path
#   llama-3.3-nemotron-49b    200 but ~42s — unusable in a chat path
_PAIRS: list[tuple[str, str]] = [
    # orchestrator (Zara herself)
    ("nvidia/nemotron-3-super-120b-a12b", "gemma4:31b-cloud"),
    # reasoning (Sia / Myra)
    ("nvidia/nemotron-3-ultra-550b-a55b", "gpt-oss:120b-cloud"),
    # vision — the Ollama side must also be multimodal; gemma4 is.
    ("nvidia/nemotron-nano-12b-v2-vl",    "gemma4:31b-cloud"),
    # coding (Rhea) — Ollama is primary here by request; kimi-k2.6 is NOT
    # entitled on NIM, so the lifeboat is the general nemotron.
    # Lifeboat is ULTRA, not super: the 2026-08-16 honesty eval showed
    # super fabricates (1-2 of 3 on grounding) while ultra scores 3/3.
    # With Ollama quota-blocked the coder silently inherited the
    # worst-grounded model available.
    ("nvidia/nemotron-3-ultra-550b-a55b", "kimi-k2.7-code:cloud"),
    # coding (Rhea) 2026-09-06, per Owner: kimi-k3 on BOTH sides, so the
    # coder runs the same model whichever backend serves it and a failover
    # no longer changes its behaviour mid-task.
    # kimi-k3:cloud MUST also appear in ZARA_THINKING_MODELS: the Ollama
    # path picks `think` from an EXACT-match set (_wants_thinking), and the
    # NIM name "moonshotai/kimi-k3" does not match the Ollama tag. With
    # think:false kimi-k3 emits ZERO tool calls and fabricates.
    # glm-5.2:cloud now takes its NIM lifeboat from the evolution row below,
    # which is the only remaining row naming it.
    ("moonshotai/kimi-k3", "kimi-k3:cloud"),
    # evolution / skill codegen — glm-5.2 on NIM is ~59s, so its lifeboat is
    # a nemotron rather than the NIM glm.
    ("nvidia/nemotron-3-ultra-550b-a55b", "glm-5.2:cloud"),
    # 2026-08-27: every remaining :cloud tag in the live roster gets a NIM
    # lifeboat. When ollama.com quota-blocks (the gpt-oss 429 storm during
    # the 2026-08-27 NIM 500s), an uncovered cloud tag died 502 outright.
    # Chat orchestrator overflow — same family as the orchestrator row.
    ("nvidia/nemotron-3-super-120b-a12b", "qwen3.5:cloud"),
    # minimax-m2 is upstream-retired on Ollama but still named in the
    # roster; if a request names it, land on the honest ultra.
    ("nvidia/nemotron-3-ultra-550b-a55b", "minimax-m2:cloud"),
    # kimi-k2.5 chat overflow — same family; kimi-k3 is a THINKING model
    # but the shim passes options through, so thinking stays on and it
    # tool-calls correctly (see probe table above).
    ("moonshotai/kimi-k3", "kimi-k2.5:cloud"),
    # 480b coder overflow — heaviest available nemotron (honesty 3/3).
    ("nvidia/nemotron-3-ultra-550b-a55b", "qwen3-coder:480b-cloud"),
    # multimodal cloud tag -> the only multimodal NIM partner.
    ("nvidia/nemotron-nano-12b-v2-vl",    "qwen3-vl:235b-cloud"),
    # aliases that appear in agents/subagent_base.py::_FALLBACK_MODELS
    ("nvidia/nemotron-3-ultra-550b-a55b", "gpt-oss:120b"),
    ("nvidia/nemotron-3-super-120b-a12b", "kimi-k2.6:cloud"),
    ("nvidia/nemotron-3-super-120b-a12b", "kimi-k2.6"),
    ("nvidia/nemotron-3-super-120b-a12b", "gemma4:31b"),
]

# Models that must NEVER fail over to the other backend. qwen3:0.6b is the
# local degraded-mode model: the whole reason it exists is that the network
# died, so routing its fallback across the network defeats the purpose.
_NO_FAILOVER = {"qwen3:0.6b"}

# ---------------------------------------------------------------------------
# Dead hulls
# ---------------------------------------------------------------------------
# Probed 2026-09-21 with a real completion each (a /api/show 200 is not proof:
# ollama.com serves retired tags over HTTP 200 with an error *body*, which is
# exactly the shape that made these look healthy in the pairing table).
#   qwen3-coder:480b-cloud  retired 2026-07-15
#   kimi-k2.5:cloud         retired 2026-07-31
#   qwen3-vl:235b-cloud     retired 2026-06-16
#   minimax-m2:cloud        retired 2026-06-16
#   gpt-oss:120b / kimi-k2.6 / gemma4:31b   bare aliases, no longer exist
# Four of the ten :cloud tags the 2026-08-27 roster sweep covered were already
# dead when it ran, so half the "lifeboats" were hulls. Two consequences, both
# fixed below: a retired tag is never used as a FAILOVER TARGET (no failing
# onto a dead hull), and never used as a first ATTEMPT (a request naming one
# goes straight to its lifeboat instead of paying a round trip to fail).
_RETIRED_OLLAMA: dict[str, str] = {
    "qwen3-coder:480b-cloud": "retired 2026-07-15",
    "kimi-k2.5:cloud": "retired 2026-07-31",
    "qwen3-vl:235b-cloud": "retired 2026-06-16",
    "minimax-m2:cloud": "retired 2026-06-16",
    "gpt-oss:120b": "bare alias, no longer exists",
    "kimi-k2.6": "bare alias, no longer exists",
    "gemma4:31b": "bare alias, no longer exists",
}
# minimaxai/minimax-m3 went end-of-life 2026-09-09 and is NOT in _PAIRS, so on
# 2026-09-21 a session switched to it 410'd with no second attempt: the shim
# returned 502 and the gateway dropped the whole turn to the local 0.6B model.
_RETIRED_NIM: dict[str, str] = {
    "minimaxai/minimax-m3": "end-of-life 2026-09-09 (410)",
    "nvidia/nemotron-3-super-120b-a12b": "404 function not found 2026-11-06",
    "nvidia/nemotron-nano-12b-v2-vl": "410 end of life 2026-11-06",
}
_RETIRED: dict[str, str] = {**_RETIRED_OLLAMA, **_RETIRED_NIM}

# Where a request that names a retired or unpaired NIM model lands. All three
# verified live 2026-09-21 (real completions, 0.26s-4.3s). Chosen for speed
# first: this path exists because something already went wrong.
_DEFAULT_LADDER: list[str] = [
    t.strip() for t in os.environ.get(
        "NIM_DEFAULT_LADDER", "gemma4:31b-cloud,qwen3.5:cloud,kimi-k2.6:cloud"
    ).split(",") if t.strip()
]


def _build_ladders() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Ordered candidate lists per direction, first row first.

    The old code collapsed _PAIRS with ``setdefault`` to a single counterpart,
    which threw away the intent already in the table: the orchestrator row is
    followed by two more general nemotron-super rows, and the reasoner by four
    more. Now they are rungs, so a request walks primary → siblings on the same
    backend → the other backend, rather than betting on one model.

    Retired tags are dropped from the candidate lists (never fail ONTO a dead
    hull) but kept as keys, so a request naming one still resolves to a live
    lifeboat instead of 502ing with no partner.
    """
    to_ollama: dict[str, list[str]] = {}
    to_nim: dict[str, list[str]] = {}
    for nim_id, ollama_tag in _PAIRS:
        if ollama_tag not in _RETIRED_OLLAMA:
            to_ollama.setdefault(nim_id, []).append(ollama_tag)
        if nim_id not in _RETIRED_NIM:
            to_nim.setdefault(ollama_tag, []).append(nim_id)
    return to_ollama, to_nim


def _build_failover_maps() -> tuple[dict[str, str], dict[str, str]]:
    """First-row-wins maps: the preferred (rung 0) partner of each model.
    Kept as the flat view the health endpoint and the roster tests read."""
    to_ollama: dict[str, str] = {}
    to_nim: dict[str, str] = {}
    for nim_id, ollama_tag in _PAIRS:
        to_ollama.setdefault(nim_id, ollama_tag)
        to_nim.setdefault(ollama_tag, nim_id)
    return to_ollama, to_nim


OLLAMA_LADDER, NIM_LADDER = _build_ladders()
OLLAMA_FALLBACK, NIM_FALLBACK = _build_failover_maps()

# Optional operator override, e.g. NIM_PAIRS_EXTRA='{"some:tag":"nvidia/x"}'
# Inserted at the FRONT: the operator's choice is tried before the table's.
_extra = os.environ.get("NIM_PAIRS_EXTRA", "").strip()
if _extra:
    try:
        for k, v in json.loads(_extra).items():
            if "/" in k:
                OLLAMA_FALLBACK[k] = v
                OLLAMA_LADDER[k] = [v, *OLLAMA_LADDER.get(k, [])]
            else:
                NIM_FALLBACK[k] = v
                NIM_LADDER[k] = [v, *NIM_LADDER.get(k, [])]
    except Exception as e:  # noqa: BLE001
        LOG.warning("NIM_PAIRS_EXTRA is not valid JSON, ignoring: %s", e)


def is_nim_model(name: str) -> bool:
    """NIM ids are namespaced (vendor/model); Ollama tags are not."""
    return "/" in (name or "")


def partners_of(name: str) -> list[str]:
    """Ordered candidate models on the other backend. Empty if none.

    A retired or unpaired NIM id lands on _DEFAULT_LADDER rather than coming
    back empty. An unpaired Ollama tag still returns [] — local models are a
    deliberate last resort and must not be sent across the network.
    """
    name = (name or "").strip()
    if not name or name in _NO_FAILOVER:
        return []
    if is_nim_model(name):
        return list(OLLAMA_LADDER.get(name) or _DEFAULT_LADDER)
    return list(NIM_LADDER.get(name) or [])


def partner_of(name: str) -> str | None:
    """The preferred (first) model on the other backend, or None if it has no
    lifeboat (unknown model, local degraded model, or deliberately excluded)."""
    return (partners_of(name) or [None])[0]


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
# The shim held NO state at all, so every request rebuilt its attempt list and
# walked into the same flapping primary: on 2026-09-21, 19 NIM 5xx against 126
# successes, each failure paying a second round trip plus a 1s sleep. Two of
# those lines (15:31:00 twice) were the SAME request, and it still crossed from
# nemotron-super to gemma4:31b-cloud on what was one transient 503.
#
# Keyed by (backend, model) rather than by backend: a dead *model* (a 410) must
# not take its backend's healthy models down with it.
_TRANSIENT_TTL = float(os.environ.get("NIM_BREAKER_TTL", "45"))
_PERMANENT_TTL = float(os.environ.get("NIM_BREAKER_TTL_PERMANENT", "900"))
_QUOTA_TTL = float(os.environ.get("NIM_BREAKER_TTL_QUOTA", "600"))
_BREAKER_FAILS = max(1, int(os.environ.get("NIM_BREAKER_FAILS", "2")))
# 400 is a malformed request: retrying it elsewhere cannot help, and it says
# nothing about the model's health. Everything else is classified below.
_PERMANENT_STATUS = {401, 402, 403, 404, 410}  # 402 = paid-only Ollama model: stop paying 3s per call to rediscover it
_QUOTA_STATUS = {429}
_NO_BREAKER = {400}


class _Breaker:
    """Short-lived failure memory, so a flap is skipped instead of re-paid."""

    def __init__(self) -> None:
        self._open_until: dict[tuple[str, str], float] = {}
        self._fails: dict[tuple[str, str], int] = {}

    def is_open(self, backend: str, model: str) -> bool:
        until = self._open_until.get((backend, model))
        if until is None:
            return False
        if time.monotonic() >= until:
            # Half-open: the window expired, let one attempt through and let
            # the outcome decide. A success below clears the count.
            self._open_until.pop((backend, model), None)
            self._fails.pop((backend, model), None)
            return False
        return True

    def note_failure(self, backend: str, model: str, status: int) -> None:
        if status in _NO_BREAKER:
            return
        key = (backend, model)
        if status in _PERMANENT_STATUS:
            # A dead hull stays dead; don't re-test it every 45 seconds.
            ttl, why = _PERMANENT_TTL, "permanent"
            self._fails[key] = _BREAKER_FAILS
        elif status in _QUOTA_STATUS:
            # NIM's 429 is a per-minute rate limit (Zara fires ~10 calls a turn);
            # a 10-minute ban dropped her onto a weak fallback that stops with
            # "wait kar". Ollama's 429 is a weekly cap, so that stays long.
            ttl, why = (float(os.environ.get("NIM_BREAKER_TTL_RATE", "45")) if backend == "nim" else _QUOTA_TTL), "quota"
            self._fails[key] = _BREAKER_FAILS
        else:
            ttl, why = _TRANSIENT_TTL, "transient"
            self._fails[key] = self._fails.get(key, 0) + 1
        if self._fails[key] >= _BREAKER_FAILS:
            if not self.is_open(backend, model):
                LOG.warning(
                    "breaker OPEN on %s(%s) for %ds (%s: %d consecutive, last %s)",
                    backend, model, int(ttl), why, self._fails[key], status)
            self._open_until[key] = time.monotonic() + ttl

    def note_success(self, backend: str, model: str) -> None:
        key = (backend, model)
        if self._open_until.pop(key, None) is not None:
            LOG.info("breaker CLOSED on %s(%s) — recovered", backend, model)
        self._fails.pop(key, None)

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "open": {f"{b}({m})": round(u - now) for (b, m), u in
                     self._open_until.items() if u > now},
            "consecutive_failures": {f"{b}({m})": n for (b, m), n in
                                     self._fails.items()},
        }

    def reset(self) -> None:
        """Forget everything. Used by the tests, and by an operator who wants
        a flapping model re-tested right now instead of in 45 seconds."""
        self._open_until.clear()
        self._fails.clear()


BREAKER = _Breaker()

class _RateGate:
    """Sliding-window limiter for the NVIDIA key (build.nvidia.com free tier is
    ~40 requests/minute for the whole key). Zara fires ~10 calls in 15 s on a
    tool turn, so she hit 429 on her own, got banned off the strong model and
    fell to a weak one. Waiting a few seconds for a slot beats failing over."""

    def __init__(self, per_minute: int, max_wait_s: float) -> None:
        self.per_minute, self.max_wait_s = per_minute, max_wait_s
        self._stamps: list[float] = []
        self._lock = None

    async def wait(self) -> float:
        import asyncio
        if self.per_minute <= 0:
            return 0.0
        if self._lock is None:
            self._lock = asyncio.Lock()
        waited = 0.0
        async with self._lock:
            while True:
                now = time.monotonic()
                self._stamps = [t for t in self._stamps if now - t < 60.0]
                if len(self._stamps) < self.per_minute:
                    self._stamps.append(now)
                    return waited
                sleep_for = 60.0 - (now - self._stamps[0]) + 0.05
                if waited + sleep_for > self.max_wait_s:
                    self._stamps.append(now)   # give up waiting; let upstream decide
                    return waited
                await asyncio.sleep(sleep_for)
                waited += sleep_for


NIM_GATE = _RateGate(int(os.environ.get("NIM_RPM", "32")),
                     float(os.environ.get("NIM_RPM_MAX_WAIT_S", "20")))

_LIFEBOATS = [t.strip() for t in os.environ.get(
    "NIM_LIFEBOATS",
    "nvidia/nemotron-3-ultra-550b-a55b,nvidia/nemotron-3.5-super-vl-120b-a12b,nvidia/nemotron-3.5-lightning-30b-a3b,mistralai/mistral-large-4-1t-a52b").split(",") if t.strip()]  # probed; 2026-11-10 mistral LAST: as a lifeboat it returns only reasoning_content (blank replies) live w/ tool calls 2026-11-06




def _attempt_plan(requested: str) -> list[tuple[str, str]]:
    """The ordered (backend, model) attempts for a request, primary first.

    One definition shared by the streaming and non-streaming paths, so their
    failover policy cannot drift apart. Rungs with an open breaker are dropped
    unless that would leave nothing to try — an open breaker is a heuristic,
    and refusing to make any attempt at all would turn a 45s penalty into a
    hard outage.
    """
    primary = "nim" if is_nim_model(requested) else "ollama"
    secondary = "ollama" if primary == "nim" else "nim"
    attempts: list[tuple[str, str]] = []
    if requested not in _RETIRED:
        attempts.append((primary, requested))
    else:
        LOG.warning("requested model %s is retired (%s) — skipping straight to "
                    "its lifeboat", requested, _RETIRED[requested])
    if FAILOVER:
        attempts += [(secondary, m) for m in partners_of(requested)]
    if not attempts:  # failover off and the requested model is retired
        attempts.append((primary, requested))
    # 2026-11-06: last-resort NIM lifeboats on EVERY plan. Ollama cloud quota
    # (429/402) plus a retired NIM model left no live rung and Zara fell to the
    # 0.6B local model. These are tried only after everything above fails.
    if FAILOVER and requested not in _NO_FAILOVER:
        _boats = list(_LIFEBOATS)
        for m in _boats:
            if m not in _RETIRED and ("nim", m) not in attempts:
                attempts.append(("nim", m))

    live = [(b, m) for b, m in attempts if not BREAKER.is_open(b, m)]
    if not live:
        LOG.warning("all %d attempt(s) have an open breaker — trying %s(%s) anyway",
                    len(attempts), *attempts[0])
        return attempts[:1]
    return live


# ---------------------------------------------------------------------------
# Ollama request  →  OpenAI/NIM request
# ---------------------------------------------------------------------------

def _convert_messages(messages: list[dict]) -> list[dict]:
    """Ollama puts images in a sibling ``images`` list of raw base64.
    OpenAI wants them inline in a content array as data: URIs. Without this
    every vision call would silently lose its image and the model would
    confidently describe nothing."""
    out: list[dict] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        imgs = m.get("images")
        if not imgs:
            out.append({k: v for k, v in m.items() if k != "images"})
            continue

        parts: list[dict] = []
        text = m.get("content") or ""
        if text:
            parts.append({"type": "text", "text": text})
        for img in imgs:
            if not isinstance(img, str):
                continue
            b64 = img.strip()
            if b64.startswith("data:"):
                uri = b64
            else:
                mime = "image/png"
                try:
                    head = base64.b64decode(b64[:24] + "==", validate=False)
                    if head[:3] == b"\xff\xd8\xff":
                        mime = "image/jpeg"
                    elif head[:4] == b"RIFF":
                        mime = "image/webp"
                except Exception:  # noqa: BLE001
                    pass
                uri = f"data:{mime};base64,{b64}"
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        out.append({"role": m.get("role", "user"), "content": parts})
    return out


# Ollama option name -> OpenAI field name. Anything not listed (num_ctx,
# num_gpu, keep_alive, ...) is a server-side concern on NIM and is dropped.
_OPTION_MAP = {
    "temperature":       "temperature",
    "top_p":             "top_p",
    "seed":              "seed",
    "stop":              "stop",
    "num_predict":       "max_tokens",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty":  "presence_penalty",
}


# 2026-12-06: the gateway/agents ship tools as a text <tools> block in the system
# prompt and expect a <tool_call> fence back. NIM now swallows that fence when the
# request has no native `tools` (blank content, finish=stop -> "blank reply from
# the model", 0 tool calls). Lift the specs out of the block and send them
# natively; the gateway already converts native tool_calls back to fence text
# (gateway.agent_loop._render_tool_calls_as_text). Off: NIM_TEXT_TOOLS_NATIVE=0.
_TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)


_DROPPED_TOOL_NAMES: set = set()


_CAPPED_SEEN: set = set()


def _text_tool_specs(body: dict) -> list:
    if os.environ.get("NIM_TEXT_TOOLS_NATIVE", "1") == "0" or body.get("tools"):
        return []
    specs: list = []
    seen: set = set()
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        txt = m.get("content")
        if not isinstance(txt, str) or "<tools>" not in txt:
            continue
        for blk in _TOOLS_BLOCK_RE.findall(txt):
            for line in blk.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    spec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                nm = spec.get("name") if isinstance(spec, dict) else None
                if (isinstance(nm, str) and nm not in seen and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", nm)
                        and nm not in _DROPPED_TOOL_NAMES and len(_DROPPED_TOOL_NAMES) < 200):
                    _DROPPED_TOOL_NAMES.add(nm)
                    LOG.warning("text tools: %r has an invalid name, not sent natively", nm[:80])
                if not isinstance(nm, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", nm) or nm in seen:
                    continue            # NIM 400s the WHOLE request on a bad/duplicate tool
                seen.add(nm)
                prm = spec.get("parameters")
                desc = spec.get("description")
                specs.append({"type": "function", "function": {
                    "name": nm,
                    "description": desc if isinstance(desc, str) else "",
                    "parameters": prm if isinstance(prm, dict) and prm
                    else {"type": "object", "properties": {}}}})
    try:
        cap = max(1, int(os.environ.get("NIM_TEXT_TOOLS_MAX", "128")))
    except ValueError:
        cap = 128
    if len(specs) > cap:
        # the rest stay text fences, which NIM swallows (blank replies): say which, once per set
        dropped = tuple(s["function"]["name"] for s in specs[cap:])
        if dropped not in _CAPPED_SEEN and len(_CAPPED_SEEN) < 50:
            _CAPPED_SEEN.add(dropped)
            LOG.warning("text tools: %d specs, only the first %d go native; text-only (calls may come "
                        "back blank): %s", len(specs), cap, ", ".join(dropped[:20]))
    return specs[:cap]


def ollama_to_nim(body: dict, nim_model: str) -> dict:
    payload: dict[str, Any] = {
        "model": nim_model,
        "messages": _convert_messages(body.get("messages") or []),
        "stream": bool(body.get("stream", False)),
    }

    opts = body.get("options") or {}
    if isinstance(opts, dict):
        for src, dst in _OPTION_MAP.items():
            if src in opts and opts[src] is not None:
                payload[dst] = opts[src]

    # Some call sites (the jobs ranker, subagent_base._llm_async) pass
    # temperature at the top level rather than inside options.
    for k in ("temperature", "top_p", "max_tokens"):
        if k in body and body[k] is not None:
            payload[k] = body[k]

    # gateway.py's job ranker relies on Ollama's format:"json" to get
    # parseable output back. The OpenAI spelling is response_format.
    if body.get("format") == "json":
        payload["response_format"] = {"type": "json_object"}

    if body.get("tools"):
        payload["tools"] = body["tools"]
    else:
        _specs = _text_tool_specs(body)
        if _specs:
            payload["tools"] = _specs

    # LOAD-BEARING. Zara sends think:false because thinking models otherwise
    # bury the answer. Verified 2026-08-16: without this the nemotrons emit
    # raw chain-of-thought straight into content with NO <think> tags to
    # strip — "The user asks: ... So we must output" reaches Telegram.
    if DISABLE_THINKING and body.get("think") is False:
        payload["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}

    return payload


# ---------------------------------------------------------------------------
# OpenAI/NIM response  →  Ollama response
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S | re.I)




def _strip_thinking(text: str) -> str:
    """Belt and braces alongside chat_template_kwargs: some models emit
     blocks inline regardless. Leaving them in poisons the Hermes
    tool-call parser and leaks reasoning into Telegram."""
    if not text:
        return ""
    # Only strip when there is an actual <think>...</think> block
    # never just because the reply contains the word "think"
    # (2026-12-12: that was eating legitimate answers like
    #  I think the answer is 42).
    if "<think>" not in text.lower():
        return text.strip() if text.strip() else ""
    cleaned = _THINK_RE.sub("", text)
    low = cleaned.lower()
    if "<think>" in low:   # unterminated -> everything after is reasoning
        cleaned = cleaned[:low.index("<think>")]
    return cleaned.strip()

_META_RE = re.compile(
    r"\s*(the user|user (is|wants|says|asked)|we (need|should|must)|i (need|should|must) "
    r"(to )?(respond|reply|answer|output)|let me|let's|okay,? (so|the|let)|ok,? so|"
    r"first,|so the (user|answer)|now,? (i|we)|the assistant|as zara,? i should)", re.I)

_TC_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S | re.I)


def _salvage_tool_calls(text: str) -> str:
    """2026-11-10: the model sometimes puts its whole turn, tool call
    included, inside a <think> block or reasoning_content, so the stripped
    reply is empty and the turn dies as 'blank reply'. Keep the tool calls
    it wrote there; never the reasoning itself."""
    return "\n".join(_TC_RE.findall(text or ""))


def _norm_tool_calls(raw: list) -> list[dict]:
    """OpenAI hands back function.arguments as a JSON *string*; Ollama uses a
    dict. agent_loop tolerates both, but the sub-agent paths do not, so
    normalise to the Ollama shape here."""
    out: list[dict] = []
    for tc in raw or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        args = fn.get("arguments", tc.get("arguments", {}))
        if isinstance(args, str):
            if not args.strip():
                args = {}
            try:
                args = json.loads(args) if args != {} else {}
            except Exception:  # noqa: BLE001
                args = {"_raw": args}
        if name:
            out.append({"function": {"name": name, "arguments": args}})
    return out


def nim_to_ollama(data: dict, model: str, elapsed_ns: int) -> dict:
    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    usage = data.get("usage") or {}
    # Build content via the same fallback chain the gateway uses:
    # stripped content -> thinking -> reasoning_content -> reasoning -> salvaged tool calls
    # This ensures thinking models (nemotron, mistral-large) don't produce blank replies.
    content = (_strip_thinking(msg.get("content") or "")
               or msg.get("thinking", "")
               or (msg.get("reasoning_content") or msg.get("reasoning") or "")
               or _salvage_tool_calls((msg.get("content") or "") + "\n"
                                      + (msg.get("reasoning_content") or "") + "\n"
                                      + (msg.get("thinking") or "")))
    # _raw_blank should reflect whether the FINAL content is empty (after fallback),
    # not the original content. Otherwise nemotron/mistral answers in reasoning_content
    # are wrongly flagged as blank and trigger spurious failover.
    # 2026-12-20: never stitch reasoning onto a reply. The 12-16 stitch leaked
    # real chain-of-thought ("I got the directory listing. Now I need to...")
    # into Telegram and Discord. Hidden reasoning is only logged.
    _rc = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    _own = _strip_thinking(msg.get("content") or "")
    if _rc and _own:
        LOG.info("reply-split %s: content=%d reasoning=%d dropped; tail=%r head=%r",
                 model, len(_own), len(_rc), _own[-40:], _rc[:90])
    raw_blank = (not content.strip() and not msg.get("tool_calls"))
    if raw_blank:
        LOG.warning("blank reply from %s: finish=%s reasoning_chars=%d usage=%s", model,
                    (choices[0].get("finish_reason") if choices else None),
                    len(msg.get("reasoning_content") or msg.get("reasoning") or ""), usage)
    return {
        "_raw_blank": raw_blank,
        "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "message": {
            "role": "assistant",
            "content": content,
            "tool_calls": _norm_tool_calls(msg.get("tool_calls") or []),
        },
        "done": True,
        "done_reason": (choices[0].get("finish_reason") if choices else "stop"),
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
        "total_duration": elapsed_ns,
    }


# ---------------------------------------------------------------------------
# Upstream calls
# ---------------------------------------------------------------------------

class UpstreamFailure(Exception):
    """A backend did not produce a usable answer. Carries enough detail to
    report honestly if the partner also fails."""

    def __init__(self, backend: str, model: str, status: int, detail: str):
        super().__init__(f"{backend}({model}) {status}: {detail}")
        self.backend = backend
        self.model = model
        self.status = status
        self.detail = detail


# ollama.com reports quota, auth and retirement as HTTP 200 with an error
# *body*, and the old code blanket-labelled all of them 502. That hid the
# distinction the failover ladder needs: a dead hull (410) must never be a
# target again, a quota block (429) lifts on its own, and only a real 5xx is
# worth another attempt. Words, not status codes — the body is all we get.
_RETIRED_MARKERS = ("retired", "no longer available", "end of life",
                    "end-of-life", "has been removed", "not found")
_QUOTA_MARKERS = ("quota", "usage limit", "rate limit", "too many requests")


def _classify_error_body(detail: str, default: int = 502) -> int:
    low = (detail or "").lower()
    if any(m in low for m in _QUOTA_MARKERS):
        return 429
    if any(m in low for m in _RETIRED_MARKERS):
        return 410
    return default


async def _call_nim(body: dict, model: str, timeout_s: int) -> dict:
    """Non-streaming NIM call with ONE retry when the model returns no answer.

    2026-12-06: nemotron-ultra sometimes reasons ("I'll use list_dir") and then
    stops with finish=stop: no content, no tool_calls. The old fallback showed
    that reasoning to the user as the reply. Retry once with thinking off, which
    produces the real tool call / answer. NIM_BLANK_RETRY=0 disables.

    2026-12-14: nemotron models ARE in _thinking_models (called with think=true).
    If they return blank (content stripped to empty, no reasoning_content), retry
    once with think=false before failing over. The 2026-12-07 comment claiming
    they were "already think=false" was incorrect — they are called with think=true."""
    res = await _call_nim_once(body, model, timeout_s)
    if (res.pop("_raw_blank", False) and os.environ.get("NIM_BLANK_RETRY", "1") != "0"
            and "mistral" not in model.lower()):   # mistral answers only in reasoning_content
        # Nemotron models are called with think=true (they're in _thinking_models).
        # Retry once with think=false: a blank think=true reply often means the
        # model put everything in reasoning_content which was empty. With
        # think=false it returns the answer in content directly.
        if model.startswith("nvidia/nemotron-"):
            LOG.warning("blank reply from nemotron %s (called with think=true) — retrying with think=false", model)
            body2 = dict(body)
            body2["think"] = False
            try:
                res2 = await _call_nim_once(body2, model, min(timeout_s, 40))
            except Exception:  # noqa: BLE001
                raise UpstreamFailure("nim", model, 502, "blank reply with think=false")
            if not res2.pop("_raw_blank", False):
                LOG.warning("nemotron %s answered with think=false after blank think=true", model)
                return res2
            raise UpstreamFailure("nim", model, 502, "blank reply after retry")
        LOG.warning("blank reply from %s: retrying once with thinking off", model)
        body2 = dict(body)
        body2["think"] = False   # never turn thinking ON: it leaks chain-of-thought into content
        try:
            res2 = await _call_nim_once(body2, model, min(timeout_s, 40))
        except Exception:  # noqa: BLE001
            return res
        if not res2.pop("_raw_blank", False):
            return res2
        # If the retry also returned blank, fail over instead of returning blank
        raise UpstreamFailure("nim", model, 502, "blank reply after retry")
    return res


async def _call_nim_once(body: dict, model: str, timeout_s: int) -> dict:
    """Single non-streaming NIM call. Returns an Ollama-shaped dict."""
    if not NIM_API_KEY:
        raise UpstreamFailure("nim", model, 503, "NVIDIA_API_KEY is not set")
    payload = ollama_to_nim(body, model)
    payload["stream"] = False
    headers = {"Authorization": f"Bearer {NIM_API_KEY}",
               "Content-Type": "application/json"}
    started = time.perf_counter_ns()
    # One retry on a transient 5xx. NIM emitted a lone 503 on 2026-08-16 and,
    # because the Ollama lifeboat was quota-blocked, the turn fell all the way
    # to the local 0.6b model. A probe one second later returned 200. 4xx is
    # never retried: 401/404/429 are answers, not blips.
    attempts = int(os.environ.get("NIM_5XX_RETRIES", "1")) + 1
    last: UpstreamFailure | None = None
    for attempt in range(attempts):
        try:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            await NIM_GATE.wait()
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(NIM_CHAT_URL, json=payload,
                                  headers=headers) as r:
                    text = await r.text()
                    if r.status != 200:
                        raise UpstreamFailure("nim", model, r.status, text[:400])
                    data = json.loads(text)
            break
        except UpstreamFailure as e:
            last = e
            if e.status >= 500 and attempt + 1 < attempts:
                LOG.warning("nim %s on %s — retrying once before failover",
                            e.status, model)
                await asyncio.sleep(1.0)
                continue
            raise
        except asyncio.TimeoutError:
            # 2026-08-27: this wrapping used to sit under a dead `try: pass`
            # after the loop, so a hung NIM call escaped raw, skipped the
            # failover chain, and the turn died as a bare aiohttp error.
            # No in-NIM retry: a 75s hang must reach the Ollama partner, not
            # double the wait.
            raise UpstreamFailure("nim", model, 504,
                                  f"timed out after {timeout_s}s")
        except Exception as e:  # noqa: BLE001
            raise UpstreamFailure("nim", model, 502, f"{type(e).__name__}: {e}")
    else:  # pragma: no cover - loop always breaks or raises
        raise last
    _res = nim_to_ollama(data, model, time.perf_counter_ns() - started)
    _m = _res.get("message") or {}
    if not (_m.get("content") or "").strip() and not _m.get("tool_calls"):
        _dump_blank(payload, "nonstream blank")
    return _res


async def _call_ollama_at(url: str, headers: dict, body: dict, model: str, timeout_s: int) -> dict:
    """Non-streaming Ollama call. Returns Ollama's dict as-is.

    Retries a 5xx once, matching _call_nim. The asymmetry was a real hole:
    an ollama.com 5xx during a NIM flap went straight to failover with no
    second look, while the identical blip on the NIM side got one.
    """
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = False
    attempts = int(os.environ.get(
        "OLLAMA_5XX_RETRIES", os.environ.get("NIM_5XX_RETRIES", "1"))) + 1
    for attempt in range(attempts):
        try:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(url, json=payload, headers=headers or None) as r:
                    text = await r.text()
                    if r.status != 200:
                        raise UpstreamFailure("ollama", model, r.status,
                                              text[:400] or f"HTTP {r.status}")
                    data = json.loads(text)
            break
        except UpstreamFailure as e:
            # 4xx is an answer, not a blip — and a 429 here is the quota block
            # this shim exists to route around, so never spend a retry on it.
            if e.status >= 500 and attempt + 1 < attempts:
                LOG.warning("ollama %s on %s — retrying once before failover",
                            e.status, model)
                await asyncio.sleep(1.0)
                continue
            raise
        except asyncio.TimeoutError:
            raise UpstreamFailure("ollama", model, 504,
                                  f"timed out after {timeout_s}s")
        except Exception as e:  # noqa: BLE001
            raise UpstreamFailure("ollama", model, 502, f"{type(e).__name__}: {e}")
    else:  # pragma: no cover - loop always breaks or raises
        raise UpstreamFailure("ollama", model, 502, "no attempt was made")
    if isinstance(data, dict) and data.get("error"):
        detail = str(data["error"])[:400]
        raise UpstreamFailure("ollama", model,
                              _classify_error_body(detail), detail)
    return data


async def _call(backend: str, body: dict, model: str, timeout_s: int) -> dict:
    return await (_call_nim if backend == "nim" else _call_ollama)(
        body, model, timeout_s)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

async def _open_nim_stream(session, body: dict, model: str):
    if not NIM_API_KEY:
        raise UpstreamFailure("nim", model, 503, "NVIDIA_API_KEY is not set")
    payload = ollama_to_nim(body, model)
    payload["stream"] = True
    headers = {"Authorization": f"Bearer {NIM_API_KEY}",
               "Content-Type": "application/json",
               "Accept": "text/event-stream"}
    await NIM_GATE.wait()
    resp = await session.post(NIM_CHAT_URL, json=payload, headers=headers)
    if resp.status != 200:
        detail = (await resp.text())[:400]
        resp.release()
        raise UpstreamFailure("nim", model, resp.status, detail)
    _LAST_SSE_PAYLOAD[resp] = payload
    return resp


# 2026-11-07: the Pi's daemon is signed in to ONE ollama.com account. When that
# account hit its weekly cap, every request fell to NVIDIA although five other
# keys in ollama_keys still had quota. On a quota/auth refusal from the daemon,
# rotate through the key pool before giving up on Ollama.
_OLLAMA_QUOTA = (401, 402, 403, 429)
_KEY_EPS = None
_KEY_COOL: dict = {}


def _ollama_key_endpoints():
    global _KEY_EPS
    if _KEY_EPS is None:
        try:
            import ollama_pool as _P
            _KEY_EPS = [e for e in _P.OllamaPool.from_env(OLLAMA_CHAT_URL).endpoints if e.key]
        except Exception as e:  # noqa: BLE001
            LOG.warning("ollama key pool unavailable: %s", type(e).__name__)
            _KEY_EPS = []
    now = time.monotonic()
    return [e for e in _KEY_EPS if _KEY_COOL.get(e.name, 0) <= now]


def _cool_key(ep, status: int) -> None:
    _KEY_COOL[ep.name] = time.monotonic() + (3600 if status == 429 else 900)


async def _call_ollama(body: dict, model: str, timeout_s: int) -> dict:
    try:
        return await _call_ollama_at(OLLAMA_CHAT_URL, {}, body, model, timeout_s)
    except UpstreamFailure as e:
        if e.status not in _OLLAMA_QUOTA:
            raise
        last = e
    for ep in _ollama_key_endpoints():
        try:
            data = await _call_ollama_at(ep.url, ep.headers(), body, ep.model_for(model), timeout_s)
            LOG.info("ollama %s served via %s (daemon account quota-blocked)", model, ep.name)
            return data
        except UpstreamFailure as e2:
            if e2.status in _OLLAMA_QUOTA:
                _cool_key(ep, e2.status)
            last = e2
    raise last


async def _open_ollama_stream_at(session, url: str, headers: dict, body: dict, model: str):
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = True
    resp = await session.post(url, json=payload, headers=headers or None)
    if resp.status != 200:
        detail = (await resp.text())[:400]
        resp.release()
        raise UpstreamFailure("ollama", model, resp.status, detail)
    return resp


async def _open_ollama_stream(session, body: dict, model: str):
    try:
        return await _open_ollama_stream_at(session, OLLAMA_CHAT_URL, {}, body, model)
    except UpstreamFailure as e:
        if e.status not in _OLLAMA_QUOTA:
            raise
        last = e
    for ep in _ollama_key_endpoints():
        try:
            resp = await _open_ollama_stream_at(session, ep.url, ep.headers(), body, ep.model_for(model))
            LOG.info("ollama %s streaming via %s (daemon account quota-blocked)", model, ep.name)
            return resp
        except UpstreamFailure as e2:
            if e2.status in _OLLAMA_QUOTA:
                _cool_key(ep, e2.status)
            last = e2
    raise last


_LAST_SSE_PAYLOAD = weakref.WeakKeyDictionary()   # per response; dies with it


def _dump_blank(payload: dict, note: str) -> None:
    """Keep the exact request behind a blank reply (local /tmp only, last 5)."""
    try:
        import glob
        fn = "/tmp/nim_blank_%d_%s.json" % (int(time.time() * 1000), os.urandom(4).hex())
        with os.fdopen(os.open(fn, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w") as fh:
            json.dump({"note": note, "payload": payload}, fh, ensure_ascii=False)
        for old in sorted(glob.glob("/tmp/nim_blank_*.json"))[:-5]:
            os.remove(old)
    except Exception:  # noqa: BLE001
        pass


async def _pump_nim_sse(upstream, out: web.StreamResponse, model: str, defer_blank: bool = False):
    """NIM streams Server-Sent Events; Ollama streams newline-delimited JSON.
    Translate chunk by chunk so Zara's edit-in-place token streaming works."""
    _stream_payload = _LAST_SSE_PAYLOAD.pop(upstream, None)
    tool_calls: list = []
    finish = "stop"
    saw_terminal = False
    wrote_content = False
    buf = b""
    async for chunk in upstream.content.iter_any():
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                saw_terminal = True
                continue
            try:
                d = json.loads(data)
            except Exception:  # noqa: BLE001
                continue
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
                saw_terminal = True
            if delta.get("tool_calls"):
                # OpenAI-style streams send ONE call as many fragments: the first
                # has id+name, the rest only an `index` and a slice of the
                # arguments string. Extending the list made each fragment its
                # own "call", so nameless ones were dropped and the real one got
                # empty args -> the model's tool call vanished -> "blank reply".
                for frag in delta["tool_calls"]:
                    if not isinstance(frag, dict):
                        continue
                    idx = frag.get("index", len(tool_calls))
                    while len(tool_calls) <= idx:
                        tool_calls.append({"function": {"name": "", "arguments": ""}})
                    cur = tool_calls[idx]["function"]
                    f = frag.get("function") or {}
                    if f.get("name"):
                        cur["name"] = f["name"]
                    a_ = f.get("arguments")
                    if isinstance(a_, dict):
                        cur["arguments"] = a_
                    elif a_:
                        cur["arguments"] = (cur["arguments"] if isinstance(cur["arguments"], str) else "") + a_
            # NIM thinking models (nemotron, etc.) stream their answer in
            # delta.reasoning_content or delta.thinking instead of content.
            # Collect all three so streaming replies aren't blank.
            piece = (delta.get("content") or ""
                     or delta.get("reasoning_content") or ""
                     or delta.get("thinking") or "")
            if piece:
                wrote_content = True
                await out.write(json.dumps({
                    "model": model,
                    "message": {"role": "assistant", "content": piece},
                    "done": False,
                }).encode() + b"\n")
    if not wrote_content and not _norm_tool_calls(tool_calls):
        LOG.warning("blank STREAM reply from %s finish=%s", model, finish)
        _dump_blank(_stream_payload or {}, "stream blank finish=%s" % finish)
    if defer_blank and not wrote_content and not _norm_tool_calls(tool_calls):
        return True        # caller retries once before sealing the stream
    if not saw_terminal and not wrote_content:
        # A truncated stream used to be sealed here with a synthetic done:true,
        # so the gateway stored an empty assistant turn and the failure was
        # indistinguishable from a reply (10 such rows, 4 on 2026-09-21 alone).
        # No terminal marker AND no content means the response carried no
        # answer at all — raise so the caller emits an error frame instead.
        # Content without a terminal marker is left alone: a usable partial
        # answer beats turning a working stream into a failure.
        raise UpstreamFailure("nim", model, 502,
                              "SSE stream ended with no content and no "
                              "finish_reason")
    await out.write(json.dumps({
        "model": model,
        "message": {"role": "assistant", "content": "",
                    "tool_calls": _norm_tool_calls(tool_calls)},
        "done": True, "done_reason": finish,
    }).encode() + b"\n")
    return False


async def _pump_ollama_ndjson(upstream, out: web.StreamResponse, model: str):
    """Verbatim copy, except for an error body. ollama.com reports quota, auth
    drops and retirement as HTTP 200 with an error object *mid-stream*, and a
    blind byte copy forwarded those as a healthy-looking (and empty) stream.
    In NDJSON the only unescaped `"error"` bytes are a key — content values are
    JSON-escaped — so this cannot trip on the model's own words."""
    async for chunk in upstream.content.iter_any():
        if b'"error"' in chunk:
            detail = chunk[:400].decode("utf-8", "replace")
            raise UpstreamFailure("ollama", model,
                                  _classify_error_body(detail), detail)
        await out.write(chunk)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def _proxy_to_ollama(request: web.Request) -> web.StreamResponse:
    """Verbatim passthrough for everything that is not chat: /api/tags,
    /api/generate, /api/embed, /api/show."""
    url = OLLAMA_UPSTREAM + request.path_qs
    body = await request.read()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length")}
    timeout = aiohttp.ClientTimeout(total=REQ_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        async with s.request(request.method, url, data=body or None,
                             headers=headers) as up:
            resp = web.StreamResponse(status=up.status)
            ctype = up.headers.get("Content-Type")
            if ctype:
                resp.content_type = ctype.split(";")[0]
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp


def _err(status: int, message: str) -> web.Response:
    """Ollama-shaped error body. gateway.ollama_llm raises on a dict with an
    'error' key even at HTTP 200, so this degrades rather than fabricates."""
    LOG.warning("shim error %s: %s", status, message)
    return web.json_response({"error": message}, status=status)


_CLIENT_GONE: tuple[type[BaseException], ...] = (
    ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
try:  # aiohttp >=3.10 declares its own reset error; it is what write_eof()
    from aiohttp import ClientConnectionResetError  # actually raises here
    _CLIENT_GONE += (ClientConnectionResetError,)
except ImportError:  # pragma: no cover
    pass


async def _write_error_frame(out: web.StreamResponse, message: str) -> None:
    """A terminal frame on an already-committed stream. gateway.ollama_llm
    raises on a dict carrying an 'error' key, so this degrades the turn
    honestly instead of passing a truncated answer off as a complete one."""
    try:
        await out.write(json.dumps({"error": message,
                                    "done": True}).encode() + b"\n")
        await out.write_eof()
    except _CLIENT_GONE:  # pragma: no cover - nobody left to tell
        pass


async def _chat_streaming(request, body, requested) -> web.StreamResponse:
    """Walk the attempt ladder; move to the next rung if one fails BEFORE any
    bytes reach the client. Once streaming has begun we are committed — a
    mid-stream death ends the stream honestly rather than silently restarting
    and duplicating text the user already saw."""
    attempts = _attempt_plan(requested)
    first = attempts[0]
    failures: list[str] = []
    timeout = aiohttp.ClientTimeout(total=REQ_TIMEOUT,
                                    sock_connect=30, sock_read=PRIMARY_TIMEOUT)
    for backend, model in attempts:
        session = aiohttp.ClientSession(timeout=timeout)
        try:
            opener = _open_nim_stream if backend == "nim" else _open_ollama_stream
            upstream = await opener(session, body, model)
        except UpstreamFailure as e:
            BREAKER.note_failure(backend, model, e.status)
            failures.append(str(e))
            await session.close()
            LOG.warning("stream %s(%s) failed pre-flight (%s) — %s", backend,
                        model, e, "trying next rung"
                        if (backend, model) != attempts[-1] else "exhausted")
            continue
        except Exception as e:  # noqa: BLE001
            BREAKER.note_failure(backend, model, 502)
            failures.append(f"{backend}({model}) {type(e).__name__}: {e}")
            await session.close()
            continue

        try:
            out = web.StreamResponse(status=200)
            out.content_type = "application/x-ndjson"
            await out.prepare(request)
            if (backend, model) != first:
                LOG.warning("FAILOVER stream: %s(%s) → %s(%s)",
                            first[0], first[1], backend, model)
            if backend == "nim":
                if await _pump_nim_sse(upstream, out, model, defer_blank=True):
                    # Nemotron models ARE called with think=true (they're in _thinking_models).
                    # Retry once with think=false: a blank think=true stream often means
                    # the model put everything in reasoning_content which was empty.
                    if model.startswith("nvidia/nemotron-"):
                        LOG.warning("blank STREAM reply from nemotron %s (called with think=true) — retrying with think=false", model)
                        _b2 = dict(body)
                        _b2["think"] = False
                        _up2 = await _open_nim_stream(session, _b2, model)
                        try:
                            if await _pump_nim_sse(_up2, out, model, defer_blank=True):
                                LOG.warning("blank STREAM reply from nemotron %s survived think=false retry", model)
                                await _write_error_frame(out, f"nim({model}) returned a blank stream twice")
                                return out
                        finally:
                            _up2.release()
                    else:
                        LOG.warning("blank STREAM reply from %s: retrying once", model)
                        _b2 = dict(body)
                        _b2["think"] = False
                        _up2 = await _open_nim_stream(session, _b2, model)
                        try:
                            if await _pump_nim_sse(_up2, out, model, defer_blank=True):
                                LOG.warning("blank STREAM reply from %s survived the retry", model)
                                await _write_error_frame(out, f"nim({model}) returned a blank stream twice")
                                return out
                        finally:
                            _up2.release()
            else:
                await _pump_ollama_ndjson(upstream, out, model)
            BREAKER.note_success(backend, model)
            await out.write_eof()
            return out
        except _CLIENT_GONE as e:
            # The client hung up mid-stream. Nothing to fail over to and
            # nothing wrong with the backend — this is what surfaced as a bare
            # aiohttp ClientConnectionResetError traceback on the SUCCESS path
            # (from write_eof) and looked for all the world like a failover bug.
            LOG.info("client went away mid-stream (%s) — not a backend failure",
                     type(e).__name__)
            return out
        except UpstreamFailure as e:
            # Committed: prepare() already sent a 200, so the ladder is closed
            # for this request. Report the death rather than sealing it with a
            # done:true that reads as a complete (empty) answer.
            BREAKER.note_failure(backend, model, e.status)
            LOG.warning("stream %s(%s) died mid-stream (%s) — committed, "
                        "cannot fail over", backend, model, e)
            await _write_error_frame(
                out, f"{backend}({model}) died mid-stream: {e}")
            return out
        except Exception as e:  # noqa: BLE001
            BREAKER.note_failure(backend, model, 502)
            LOG.warning("stream %s(%s) died mid-stream (%s: %s) — committed, "
                        "cannot fail over", backend, model, type(e).__name__, e)
            await _write_error_frame(
                out, f"{backend}({model}) died mid-stream: "
                     f"{type(e).__name__}: {e}")
            return out
        finally:
            upstream.release()
            await session.close()

    return _err(502, "shim: all backends failed — " + " | ".join(failures))


async def handle_chat(request: web.Request) -> web.StreamResponse:
    if PASSTHROUGH:
        return await _proxy_to_ollama(request)

    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return _err(400, "shim: request body is not JSON")

    requested = (body.get("model") or "").strip()
    if not requested:
        return _err(400, "shim: no model specified")

    if body.get("stream"):
        return await _chat_streaming(request, body, requested)

    attempts = _attempt_plan(requested)
    first = attempts[0]
    failures: list[str] = []
    deadline = time.monotonic() + TOTAL_BUDGET
    for i, (backend, model) in enumerate(attempts):
        # The last attempt gets the full budget; earlier ones trip sooner so
        # a hung primary does not eat the whole timeout before we retry. Then
        # clamp to whatever is left of the total walk budget.
        budget = REQ_TIMEOUT if i == len(attempts) - 1 else PRIMARY_TIMEOUT
        remaining = deadline - time.monotonic()
        if i and remaining < 1.0:
            failures.append(
                f"failover budget of {TOTAL_BUDGET:.0f}s exhausted after "
                f"{i} attempt(s)")
            LOG.warning("failover budget of %.0fs exhausted after %d of %d "
                        "attempt(s) — stopping rather than making the user "
                        "wait longer", TOTAL_BUDGET, i, len(attempts))
            break
        budget = min(budget, max(1, int(remaining)))
        t0 = time.perf_counter()
        try:
            data = await _call(backend, body, model, budget)
        except UpstreamFailure as e:
            BREAKER.note_failure(backend, model, e.status)
            failures.append(str(e))
            LOG.warning("%s(%s) failed (%s) — %s", backend, model, e,
                        "trying next rung" if i + 1 < len(attempts)
                        else "exhausted")
            continue

        BREAKER.note_success(backend, model)
        ms = int((time.perf_counter() - t0) * 1000)
        if (backend, model) != first:
            LOG.warning("FAILOVER: %s → %s(%s) after: %s",
                        requested, backend, model, "; ".join(failures))
        LOG.info("chat %s via %s(%s) | %d prompt / %d completion tok | %dms",
                 requested, backend, model,
                 data.get("prompt_eval_count", 0),
                 data.get("eval_count", 0), ms)
        return web.json_response(data)

    return _err(502, "shim: all backends failed — " + " | ".join(failures))


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "shim": "nim_shim",
        "passthrough": PASSTHROUGH,
        "failover": FAILOVER,
        "key_present": bool(NIM_API_KEY),
        "nim_chat_url": NIM_CHAT_URL,
        "ollama_upstream": OLLAMA_UPSTREAM,
        "pairs_nim_to_ollama": OLLAMA_FALLBACK,
        "pairs_ollama_to_nim": NIM_FALLBACK,
        "ladders_nim_to_ollama": OLLAMA_LADDER,
        "ladders_ollama_to_nim": NIM_LADDER,
        "default_ladder": _DEFAULT_LADDER,
        "retired": _RETIRED,
        "no_failover": sorted(_NO_FAILOVER),
        "timeouts": {"request_s": REQ_TIMEOUT, "per_attempt_s": PRIMARY_TIMEOUT,
                     "total_walk_budget_s": TOTAL_BUDGET},
        "breaker": BREAKER.snapshot(),
        "breaker_policy": {
            "transient_ttl_s": _TRANSIENT_TTL,
            "permanent_ttl_s": _PERMANENT_TTL,
            "quota_ttl_s": _QUOTA_TTL,
            "consecutive_failures_to_open": _BREAKER_FAILS,
            "permanent_statuses": sorted(_PERMANENT_STATUS),
            "quota_statuses": sorted(_QUOTA_STATUS),
            "never_opens_on": sorted(_NO_BREAKER),
        },
    })


def make_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/api/chat", handle_chat)
    app.router.add_get("/shim/health", handle_health)
    app.router.add_route("*", "/{tail:.*}", _proxy_to_ollama)
    return app


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("NIM_SHIM_LOGLEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOG.info("nim_shim on %s:%d | key=%s failover=%s | %d NIM→Ollama, "
             "%d Ollama→NIM ladders",
             LISTEN_HOST, LISTEN_PORT, "yes" if NIM_API_KEY else "NO",
             FAILOVER, len(OLLAMA_LADDER), len(NIM_LADDER))
    # Log the resolved rungs, not just their count: the 2026-08-27 roster sweep
    # that built the old pair table counted four tags as lifeboats for months
    # after ollama.com had retired them, and nothing anywhere said so.
    for nim_id in sorted(OLLAMA_LADDER):
        LOG.info("  ladder %s → %s", nim_id,
                 " → ".join(OLLAMA_LADDER[nim_id]) or "(none)")
    for tag in sorted(NIM_LADDER):
        LOG.info("  ladder %s → %s", tag, " → ".join(NIM_LADDER[tag]) or "(none)")
    if _RETIRED:
        LOG.warning("retired models known dead, never used as rungs: %s",
                    ", ".join(f"{k} ({v})" for k, v in sorted(_RETIRED.items())))
    web.run_app(make_app(), host=LISTEN_HOST, port=LISTEN_PORT,
                access_log=None)


if __name__ == "__main__":
    main()
