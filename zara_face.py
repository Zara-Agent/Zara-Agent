#!/usr/bin/env python3
"""zara_face — Zara's own face, served from the Pi.

Same-origin on the Pi, so there are NO tunnels: the brain (zara-web :8092) and
her voice (zara-tts :8078) are both localhost here. That is the whole reason this
belongs on the Pi rather than on the controller.

POST /api/say {"text": ...} -> {"reply": ..., "audio": <ogg b64>}
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from pathlib import Path

import aiohttp
from aiohttp import web

LOG = logging.getLogger("zara_face")
HERE = Path(os.environ.get("ZARA_FACE_DIR",
                            "/home/user/storage/zara-face")).resolve()
HOST = os.environ.get("ZARA_FACE_HOST", "0.0.0.0")
PORT = int(os.environ.get("ZARA_FACE_PORT", "8093"))
WEB_DIR = Path(os.environ.get("ZARA_WEB_DIR", "/opt/zara"))
BRAIN = os.environ.get("ZARA_BRAIN_URL", "http://127.0.0.1:8092/api/send")
TTS = os.environ.get("ZARA_TTS_URL", "http://127.0.0.1:8078/tts")
CHAT_ID = os.environ.get("ZARA_FACE_CHAT_ID", "123456789")

ASSETS = {"base.png", "blink.png", "face.json", "index.html",
          "mouth_0.png", "mouth_1.png", "mouth_2.png", "mouth_3.png"}


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "index.html")


async def asset(request: web.Request) -> web.FileResponse:
    name = request.match_info["name"]
    if name not in ASSETS:
        raise web.HTTPNotFound()
    return web.FileResponse(HERE / name)


async def say(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    text = (body.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "empty"}, status=400)

    timeout = aiohttp.ClientTimeout(total=300)
    toks, final, err = [], None, None
    try:
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.post(BRAIN, json={"text": text}) as r:
                buf = ""
                async for chunk in r.content.iter_any():
                    buf += chunk.decode("utf-8", "replace")
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        line = block.strip()
                        if not line.startswith("data: "):
                            continue
                        ev = json.loads(line[6:])
                        t = ev.get("t")
                        if t == "tok":
                            toks.append(ev.get("d") or "")
                        elif t == "done":
                            final = (ev.get("d") or {}).get("text")
                        elif t == "error":
                            err = str(ev.get("d"))[:200]
    except Exception as e:
        LOG.warning("brain call failed: %s", e)
        return web.json_response(
            {"error": f"brain unreachable: {type(e).__name__}"}, status=502)

    reply = (final or "".join(toks)).strip()
    if not reply:
        return web.json_response({"error": err or "empty reply"}, status=502)

    audio_b64 = None
    try:
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=120)) as s:
            async with s.post(TTS, json={"text": reply}) as r:
                if r.status == 200:
                    audio_b64 = base64.b64encode(await r.read()).decode("ascii")
    except Exception as e:
        err = f"tts failed: {type(e).__name__}"
        LOG.warning("tts call failed: %s", e)

    LOG.info("turn ok: reply=%d chars audio=%s",
             len(reply), bool(audio_b64))
    return web.json_response({"reply": reply, "audio": audio_b64, "warn": err})


async def health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "port": PORT})


def make_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_post("/api/say", say)
    app.router.add_get("/assets/{name}", asset)
    # assets are referenced as "assets/x.png" from the page
    app.router.add_get("/{name}", asset)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    web.run_app(make_app(), host=HOST, port=PORT, print=None,
                access_log=None)
