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


def _build_failover_maps() -> tuple[dict[str, str], dict[str, str]]:
    """First row wins, so the orchestrator pair defines nemotron-3-super's
    Ollama lifeboat even though the coder row names it again."""
    to_ollama: dict[str, str] = {}
    to_nim: dict[str, str] = {}
    for nim_id, ollama_tag in _PAIRS:
        to_ollama.setdefault(nim_id, ollama_tag)
        to_nim.setdefault(ollama_tag, nim_id)
    return to_ollama, to_nim


OLLAMA_FALLBACK, NIM_FALLBACK = _build_failover_maps()

# Optional operator override, e.g. NIM_PAIRS_EXTRA='{"some:tag":"nvidia/x"}'
_extra = os.environ.get("NIM_PAIRS_EXTRA", "").strip()
if _extra:
    try:
        for k, v in json.loads(_extra).items():
            if "/" in k:
                OLLAMA_FALLBACK[k] = v
            else:
                NIM_FALLBACK[k] = v
    except Exception as e:  # noqa: BLE001
        LOG.warning("NIM_PAIRS_EXTRA is not valid JSON, ignoring: %s", e)


def is_nim_model(name: str) -> bool:
    """NIM ids are namespaced (vendor/model); Ollama tags are not."""
    return "/" in (name or "")


def partner_of(name: str) -> str | None:
    """The same role's model on the other backend, or None if it has no
    lifeboat (unknown model, or deliberately excluded)."""
    name = (name or "").strip()
    if not name or name in _NO_FAILOVER:
        return None
    return (OLLAMA_FALLBACK if is_nim_model(name) else NIM_FALLBACK).get(name)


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

    # LOAD-BEARING. Zara sends think:false because thinking models otherwise
    # bury the answer. Verified 2026-08-16: without this the nemotrons emit
    # raw chain-of-thought straight into content with NO <think> tags to
    # strip — "The user asks: ... So we must output" reaches Telegram.
    if DISABLE_THINKING and body.get("think") is False:
        payload["chat_template_kwargs"] = {"thinking": False}

    return payload


# ---------------------------------------------------------------------------
# OpenAI/NIM response  →  Ollama response
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S | re.I)


def _strip_thinking(text: str) -> str:
    """Belt and braces alongside chat_template_kwargs: some models emit
    <think> blocks inline regardless. Leaving them in poisons the Hermes
    tool-call parser and leaks reasoning into Telegram."""
    if not text or "<think>" not in text.lower():
        return text
    cleaned = _THINK_RE.sub("", text)
    low = cleaned.lower()
    if "<think>" in low:   # unterminated → everything after is reasoning
        cleaned = cleaned[:low.index("<think>")]
    return cleaned.strip()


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
            try:
                args = json.loads(args)
            except Exception:  # noqa: BLE001
                args = {"_raw": args}
        if name:
            out.append({"function": {"name": name, "arguments": args}})
    return out


def nim_to_ollama(data: dict, model: str, elapsed_ns: int) -> dict:
    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    usage = data.get("usage") or {}
    return {
        "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "message": {
            "role": "assistant",
            "content": _strip_thinking(msg.get("content") or ""),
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


async def _call_nim(body: dict, model: str, timeout_s: int) -> dict:
    """Non-streaming NIM call. Returns an Ollama-shaped dict."""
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
    return nim_to_ollama(data, model, time.perf_counter_ns() - started)


async def _call_ollama(body: dict, model: str, timeout_s: int) -> dict:
    """Non-streaming Ollama call. Returns Ollama's dict as-is."""
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = False
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.post(OLLAMA_CHAT_URL, json=payload) as r:
                text = await r.text()
                if r.status != 200:
                    raise UpstreamFailure("ollama", model, r.status, text[:400])
                data = json.loads(text)
    except UpstreamFailure:
        raise
    except asyncio.TimeoutError:
        raise UpstreamFailure("ollama", model, 504,
                              f"timed out after {timeout_s}s")
    except Exception as e:  # noqa: BLE001
        raise UpstreamFailure("ollama", model, 502, f"{type(e).__name__}: {e}")
    # Ollama reports auth drops as HTTP 200 with an error body — the exact
    # case that made cloud outages look like empty successes.
    if isinstance(data, dict) and data.get("error"):
        raise UpstreamFailure("ollama", model, 502, str(data["error"])[:400])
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
    resp = await session.post(NIM_CHAT_URL, json=payload, headers=headers)
    if resp.status != 200:
        detail = (await resp.text())[:400]
        resp.release()
        raise UpstreamFailure("nim", model, resp.status, detail)
    return resp


async def _open_ollama_stream(session, body: dict, model: str):
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = True
    resp = await session.post(OLLAMA_CHAT_URL, json=payload)
    if resp.status != 200:
        detail = (await resp.text())[:400]
        resp.release()
        raise UpstreamFailure("ollama", model, resp.status, detail)
    return resp


async def _pump_nim_sse(upstream, out: web.StreamResponse, model: str):
    """NIM streams Server-Sent Events; Ollama streams newline-delimited JSON.
    Translate chunk by chunk so Zara's edit-in-place token streaming works."""
    tool_calls: list = []
    finish = "stop"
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
                continue
            try:
                d = json.loads(data)
            except Exception:  # noqa: BLE001
                continue
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])
            piece = delta.get("content") or ""
            if piece:
                await out.write(json.dumps({
                    "model": model,
                    "message": {"role": "assistant", "content": piece},
                    "done": False,
                }).encode() + b"\n")
    await out.write(json.dumps({
        "model": model,
        "message": {"role": "assistant", "content": "",
                    "tool_calls": _norm_tool_calls(tool_calls)},
        "done": True, "done_reason": finish,
    }).encode() + b"\n")


async def _pump_ollama_ndjson(upstream, out: web.StreamResponse):
    async for chunk in upstream.content.iter_any():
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


async def _chat_streaming(request, body, primary, primary_model,
                          partner_model) -> web.StreamResponse:
    """Try the primary; if it fails BEFORE any bytes reach the client, fall
    over to the partner. Once streaming has begun we are committed — a
    mid-stream death ends the stream honestly rather than silently
    restarting and duplicating text the user already saw."""
    secondary = "ollama" if primary == "nim" else "nim"
    attempts = [(primary, primary_model)]
    if FAILOVER and partner_model:
        attempts.append((secondary, partner_model))

    failures: list[str] = []
    timeout = aiohttp.ClientTimeout(total=REQ_TIMEOUT,
                                    sock_connect=30, sock_read=PRIMARY_TIMEOUT)
    for backend, model in attempts:
        session = aiohttp.ClientSession(timeout=timeout)
        try:
            opener = _open_nim_stream if backend == "nim" else _open_ollama_stream
            upstream = await opener(session, body, model)
        except UpstreamFailure as e:
            failures.append(str(e))
            await session.close()
            LOG.warning("stream %s failed pre-flight (%s) — %s", backend, e,
                        "failing over" if len(failures) < len(attempts)
                        else "exhausted")
            continue
        except Exception as e:  # noqa: BLE001
            failures.append(f"{backend}({model}) {type(e).__name__}: {e}")
            await session.close()
            continue

        try:
            out = web.StreamResponse(status=200)
            out.content_type = "application/x-ndjson"
            await out.prepare(request)
            if backend != primary:
                LOG.warning("FAILOVER stream: %s(%s) → %s(%s)",
                            primary, primary_model, backend, model)
            if backend == "nim":
                await _pump_nim_sse(upstream, out, model)
            else:
                await _pump_ollama_ndjson(upstream, out)
            await out.write_eof()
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

    primary = "nim" if is_nim_model(requested) else "ollama"
    partner = partner_of(requested)

    if body.get("stream"):
        return await _chat_streaming(request, body, primary, requested, partner)

    secondary = "ollama" if primary == "nim" else "nim"
    attempts = [(primary, requested)]
    if FAILOVER and partner:
        attempts.append((secondary, partner))

    failures: list[str] = []
    for i, (backend, model) in enumerate(attempts):
        # The last attempt gets the full budget; earlier ones trip sooner so
        # a hung primary does not eat the whole timeout before we retry.
        budget = REQ_TIMEOUT if i == len(attempts) - 1 else PRIMARY_TIMEOUT
        t0 = time.perf_counter()
        try:
            data = await _call(backend, body, model, budget)
        except UpstreamFailure as e:
            failures.append(str(e))
            LOG.warning("%s failed (%s) — %s", backend, e,
                        "failing over" if i + 1 < len(attempts) else "exhausted")
            continue

        ms = int((time.perf_counter() - t0) * 1000)
        if backend != primary:
            LOG.warning("FAILOVER: %s(%s) → %s(%s) after: %s",
                        primary, requested, backend, model, "; ".join(failures))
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
        "no_failover": sorted(_NO_FAILOVER),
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
             "%d Ollama→NIM pairs",
             LISTEN_HOST, LISTEN_PORT, "yes" if NIM_API_KEY else "NO",
             FAILOVER, len(OLLAMA_FALLBACK), len(NIM_FALLBACK))
    web.run_app(make_app(), host=LISTEN_HOST, port=LISTEN_PORT,
                access_log=None)


if __name__ == "__main__":
    main()
