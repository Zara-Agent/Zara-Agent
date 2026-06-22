"""tts_server.py — LAN TTS for the desktop orb.

POST /tts {"text": "..."} -> Zara's voice (edge-tts en-IE-EmilyNeural) as OGG.
LAN-only (port 8078, NOT tunnelled) so no auth needed. Started by start-all.sh.
"""
import os
import tempfile
from pathlib import Path

from aiohttp import web

PORT = int(os.environ.get("ZARA_TTS_PORT", "8078"))


async def handle_tts(request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    text = (data.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "empty text"}, status=400)
    from utils.voice_handler import synthesize_voice
    fd, tmp = tempfile.mkstemp(suffix=".ogg")
    os.close(fd)
    p = Path(tmp)
    try:
        ok = await synthesize_voice(text, p, max_chars=2000)
        if not ok or not p.exists() or p.stat().st_size < 100:
            return web.json_response({"error": "synth failed"}, status=500)
        return web.Response(body=p.read_bytes(), content_type="audio/ogg")
    finally:
        try:
            p.unlink()
        except OSError:
            pass


async def handle_health(request):
    return web.json_response({"ok": True})


def main():
    app = web.Application()
    app.router.add_post("/tts", handle_tts)
    app.router.add_get("/health", handle_health)
    print(f"tts_server: Zara voice on 0.0.0.0:{PORT}")
    web.run_app(app, host="0.0.0.0", port=PORT, print=None)


if __name__ == "__main__":
    main()
