#!/usr/bin/env python3
"""anthropic_shim — serve the Anthropic Messages API from NIM.

Lets Claude Code run against nemotron-3-super on the NVIDIA key instead of an
Anthropic subscription:

    ANTHROPIC_BASE_URL=http://127.0.0.1:11436
    ANTHROPIC_AUTH_TOKEN=dummy
    claude -p "..."

Why super and not the model Zara runs on: measured 2026-08-16, super scores
3/3 on STRUCTURED tool calling (a `tools` array, structured tool_calls back)
at ~2-3.6s, while scoring only 1-2/3 on the Hermes text protocol Zara's
gateway uses. Claude Code is entirely structured-tools, so the two benchmarks
disagree and this is the one that applies. ultra is also 3/3 but spikier
(12.8s outlier); lightning-30b is faster warm but has a 9.6s cold start.

TRANSLATION
  Anthropic                          OpenAI
  ---------                          ------
  system: str | [blocks]          -> messages[0] role=system
  content: str | [text blocks]    -> content string
  {type: tool_use, id, name, input}  -> assistant.tool_calls[]
  {type: tool_result, tool_use_id}   -> role=tool message
  tools[].input_schema            -> tools[].function.parameters
  stop_reason end_turn/tool_use   <- finish_reason stop/tool_calls

STREAMING: the upstream call is non-streaming and the Anthropic SSE event
sequence is synthesised from the completed response. Claude Code gets a
protocol-correct stream; it just arrives in one burst rather than token by
token. Correctness first -- real passthrough streaming can come later if the
latency proves annoying.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid

import asyncio
import aiohttp
from aiohttp import web

LOG = logging.getLogger("anthropic_shim")

NIM_BASE = os.environ.get("NIM_BASE_URL",
                          "https://integrate.api.nvidia.com/v1").rstrip("/")
NIM_CHAT = NIM_BASE + "/chat/completions"
NIM_KEY = os.environ.get("NVIDIA_API_KEY", "").strip()

# 2026-11-06: nemotron-3-super was retired on NIM (404) and Rhea died with it.
BACKEND_MODEL = os.environ.get("ANTHROPIC_SHIM_MODEL",
                               "nvidia/nemotron-3-ultra-550b-a55b")
# Tried in order when the model above errors (404/410/429/5xx).
FALLBACK_MODELS = [m.strip() for m in os.environ.get(
    "ANTHROPIC_SHIM_FALLBACKS",
    "nvidia/nemotron-3-ultra-550b-a55b,nvidia/nemotron-3.5-super-vl-120b-a12b,mistralai/mistral-large-4-1t-a52b,nvidia/nemotron-3.5-lightning-30b-a3b").split(",") if m.strip()]
PORT = int(os.environ.get("ANTHROPIC_SHIM_PORT", "11436"))
HOST = os.environ.get("ANTHROPIC_SHIM_HOST", "127.0.0.1")
TIMEOUT = int(os.environ.get("ANTHROPIC_SHIM_TIMEOUT", "300"))


# ---------------------------------------------------------------------------
# Anthropic request -> OpenAI request
# ---------------------------------------------------------------------------

def _text_of(content) -> str:
    """Anthropic content is a string or a list of blocks."""
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text") or "")
        elif isinstance(b, str):
            out.append(b)
    return "\n".join(out)


def to_openai(body: dict) -> dict:
    msgs: list[dict] = []

    system = body.get("system")
    if system:
        msgs.append({"role": "system", "content": _text_of(system)})

    for m in body.get("messages") or []:
        role = m.get("role")
        content = m.get("content")

        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue

        blocks = content or []
        tool_calls = []
        texts = []
        tool_results = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text":
                texts.append(b.get("text") or "")
            elif t == "tool_use":
                tool_calls.append({
                    "id": b.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": b.get("name") or "",
                                 "arguments": json.dumps(b.get("input") or {})},
                })
            elif t == "tool_result":
                # Anthropic puts tool results in a USER message; OpenAI wants
                # a separate role=tool message keyed by the call id.
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": b.get("tool_use_id") or "",
                    "content": _text_of(b.get("content")) or "",
                })

        if role == "assistant" and tool_calls:
            msgs.append({"role": "assistant",
                         "content": "\n".join(texts) or None,
                         "tool_calls": tool_calls})
        elif tool_results:
            # emit any leading text first, then each tool result
            if any(texts):
                msgs.append({"role": "user", "content": "\n".join(texts)})
            msgs.extend(tool_results)
        else:
            msgs.append({"role": role, "content": "\n".join(texts)})

    payload: dict = {
        "model": BACKEND_MODEL,
        "messages": msgs,
        "stream": False,
        "max_tokens": body.get("max_tokens") or 4096,
    }
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        payload["stop"] = body["stop_sequences"]

    tools = body.get("tools")
    if tools:
        payload["tools"] = [{
            "type": "function",
            "function": {
                "name": t.get("name"),
                "description": t.get("description") or "",
                "parameters": t.get("input_schema") or {"type": "object",
                                                        "properties": {}},
            }} for t in tools if isinstance(t, dict)]

    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        kind = tc.get("type")
        if kind == "auto":
            payload["tool_choice"] = "auto"
        elif kind == "any":
            payload["tool_choice"] = "required"
        elif kind == "tool" and tc.get("name"):
            payload["tool_choice"] = {"type": "function",
                                      "function": {"name": tc["name"]}}
    return payload


# ---------------------------------------------------------------------------
# OpenAI response -> Anthropic response
# ---------------------------------------------------------------------------

_STOP = {"stop": "end_turn", "length": "max_tokens",
         "tool_calls": "tool_use", "content_filter": "end_turn"}


def to_anthropic(data: dict, req_model: str) -> dict:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}

    blocks: list[dict] = []
    text = msg.get("content")
    if text:
        blocks.append({"type": "text", "text": text})

    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:                                  # noqa: BLE001
                args = {"_raw": args}
        blocks.append({"type": "tool_use",
                       "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                       "name": fn.get("name") or "",
                       "input": args or {}})

    if not blocks:
        blocks = [{"type": "text", "text": ""}]

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": blocks,
        "stop_reason": _STOP.get(choice.get("finish_reason") or "stop",
                                 "end_turn"),
        "stop_sequence": None,
        "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                  "output_tokens": usage.get("completion_tokens", 0)},
    }


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

async def _call_nim(payload: dict) -> dict:
    """Primary model, then FALLBACK_MODELS on a backend error."""
    models = [payload.get("model") or BACKEND_MODEL]
    models += [m for m in FALLBACK_MODELS if m not in models]
    last = None
    for m in models:
        try:
            return await _call_nim_once({**payload, "model": m})
        except (web.HTTPBadGateway, asyncio.TimeoutError, aiohttp.ClientError) as e:
            last = e
            LOG.warning("nim model %s failed (%s), trying next", m, type(e).__name__)
    raise last


async def _call_nim_once(payload: dict) -> dict:
    if not NIM_KEY:
        raise web.HTTPBadGateway(text=json.dumps(
            {"type": "error", "error": {"type": "api_error",
                                        "message": "NVIDIA_API_KEY not set"}}))
    timeout = aiohttp.ClientTimeout(total=TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        async with s.post(NIM_CHAT, json=payload, headers={
                "Authorization": f"Bearer {NIM_KEY}",
                "Content-Type": "application/json"}) as r:
            txt = await r.text()
            if r.status != 200:
                LOG.warning("nim %s: %s", r.status, txt[:200])
                raise web.HTTPBadGateway(text=json.dumps(
                    {"type": "error",
                     "error": {"type": "api_error",
                               "message": f"NIM {r.status}: {txt[:300]}"}}),
                    content_type="application/json")
            return json.loads(txt)


def _sse(event: str, data: dict) -> bytes:
    return (f"event: {event}\ndata: {json.dumps(data)}\n\n").encode()


async def handle_messages(request: web.Request) -> web.StreamResponse:
    try:
        body = await request.json()
    except Exception:                                          # noqa: BLE001
        return web.json_response(
            {"type": "error", "error": {"type": "invalid_request_error",
                                        "message": "body is not JSON"}},
            status=400)

    req_model = body.get("model") or BACKEND_MODEL
    payload = to_openai(body)
    t0 = time.perf_counter()
    data = await _call_nim(payload)
    out = to_anthropic(data, req_model)
    ms = int((time.perf_counter() - t0) * 1000)
    ntools = sum(1 for b in out["content"] if b["type"] == "tool_use")
    LOG.info("messages -> %s | %d in / %d out tok | %d tool_use | %dms",
             BACKEND_MODEL, out["usage"]["input_tokens"],
             out["usage"]["output_tokens"], ntools, ms)

    if not body.get("stream"):
        return web.json_response(out)

    # Synthesise the Anthropic SSE sequence from the finished reply.
    resp = web.StreamResponse(status=200)
    resp.content_type = "text/event-stream"
    resp.headers["Cache-Control"] = "no-cache"
    await resp.prepare(request)

    await resp.write(_sse("message_start", {
        "type": "message_start",
        "message": {**{k: out[k] for k in ("id", "type", "role", "model")},
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": out["usage"]["input_tokens"],
                              "output_tokens": 0}}}))

    for i, block in enumerate(out["content"]):
        if block["type"] == "text":
            await resp.write(_sse("content_block_start", {
                "type": "content_block_start", "index": i,
                "content_block": {"type": "text", "text": ""}}))
            if block["text"]:
                await resp.write(_sse("content_block_delta", {
                    "type": "content_block_delta", "index": i,
                    "delta": {"type": "text_delta", "text": block["text"]}}))
        else:  # tool_use
            await resp.write(_sse("content_block_start", {
                "type": "content_block_start", "index": i,
                "content_block": {"type": "tool_use", "id": block["id"],
                                  "name": block["name"], "input": {}}}))
            await resp.write(_sse("content_block_delta", {
                "type": "content_block_delta", "index": i,
                "delta": {"type": "input_json_delta",
                          "partial_json": json.dumps(block["input"])}}))
        await resp.write(_sse("content_block_stop",
                              {"type": "content_block_stop", "index": i}))

    await resp.write(_sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": out["stop_reason"], "stop_sequence": None},
        "usage": {"output_tokens": out["usage"]["output_tokens"]}}))
    await resp.write(_sse("message_stop", {"type": "message_stop"}))
    await resp.write_eof()
    return resp


async def handle_count_tokens(request: web.Request) -> web.Response:
    """Claude Code may probe this. ~4 chars per token is close enough for
    budgeting; NIM does not expose a tokenizer endpoint."""
    try:
        body = await request.json()
    except Exception:                                          # noqa: BLE001
        body = {}
    blob = json.dumps(body.get("messages") or []) + json.dumps(
        body.get("system") or "")
    return web.json_response({"input_tokens": max(1, len(blob) // 4)})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"shim": "anthropic_shim",
                              "backend_model": BACKEND_MODEL,
                              "nim": NIM_CHAT,
                              "key_present": bool(NIM_KEY)})


def make_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/messages", handle_messages)
    app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
    app.router.add_get("/shim/health", handle_health)
    return app


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("ANTHROPIC_SHIM_LOGLEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOG.info("anthropic_shim on %s:%d -> %s (key=%s)",
             HOST, PORT, BACKEND_MODEL, "yes" if NIM_KEY else "NO")
    web.run_app(make_app(), host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
