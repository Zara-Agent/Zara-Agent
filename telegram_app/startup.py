"""Start-up checks: the model server and the tunnel."""

from core.config import MODEL, OLLAMA_URL
from telegram_app.log import logger


def _check_ollama():
    import requests
    try:
        r = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL in models:
            print(f"✅ Model: {MODEL}")
        else:
            print(f"⚠️  Model '{MODEL}' not found. Available: {models}")
    except Exception as e:
        print(f"⚠️  Ollama: {e}")


def _start_tunnel():
    """Start the cloudflared tunnel.  Idempotent: kills any existing
    tunnel processes first so we don't accumulate duplicates on restart.

    Runs the **zara** tunnel (example.com → :8090 PWA,
    example.com → :8080 webhook per ~/.cloudflared/config.yml).
    The old 'agent' tunnel was deleted upstream; we also reap any stray
    'agent' runners so they stop returning 530.
    """
    try:
        import shutil, subprocess as _sp
        if not shutil.which("cloudflared"):
            print("⚠️  cloudflared not found — webhook only on local network")
            return
        # Reap any existing tunnel runners (the new zara AND the dead agent).
        for pat in ("cloudflared tunnel run zara", "cloudflared tunnel run agent"):
            try:
                _sp.run(["pkill", "-9", "-f", pat],
                        check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            except Exception:
                pass
        # Brief grace period so the port is released
        import time as _t; _t.sleep(0.5)
        _sp.Popen(
            ["cloudflared", "tunnel", "run", "zara"],
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        print("🌐 Cloudflare tunnel started (zara)")
    except Exception as e:
        logger.error(f"Tunnel start error: {e}")
