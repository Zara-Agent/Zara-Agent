"""Routes: login, dashboard, PWA files, fonts, icons and ping."""

import base64
import hashlib
import json
from pathlib import Path
from zara_server_app.config import SESSION_TTL, ZARA_PASSWORD
from zara_server_app.dashboard_page import _DASHBOARD_HTML
from zara_server_app.pwa_assets import (
    _FONTS_CSS,
    _ICON_PNG_B64,
    _MANIFEST,
    _SW_JS,
)
from zara_server_app.login_page import _LOGIN_HTML
from zara_server_app.auth import _get_session, _new_session, _sessions
from zara_server_app.store import _mode_state
from datetime import datetime
from zara_server_app import push
from aiohttp import web


# ── Template renderer ─────────────────────────────────────────────────────────

def _render_dashboard() -> str:
    """Inject dynamic JS vars into the dashboard template.

    The dashboard NEVER embeds WEBHOOK_SECRET or WIDGET_HMAC_SECRET. The
    HMAC secret is held only on the server; the widget snippet is shown
    on the dashboard as a static template (no secret values substituted)
    so the page source contains neither credential.
    """
    js_vars = (
        f"const VAPID_PUBLIC = {json.dumps(push._vapid_public or '')};\n"
        f"let ZARA_MODE    = {json.dumps(_mode_state['mode'])};\n"
    )
    return _DASHBOARD_HTML.replace("/* ZARA_DYNAMIC_VARS */", js_vars)


# ── Route handlers ────────────────────────────────────────────────────────────

async def handle_login_get(request: web.Request) -> web.Response:
    if _get_session(request):
        raise web.HTTPFound("/")
    return web.Response(
        text=_LOGIN_HTML.replace("__ERROR__", ""),
        content_type="text/html",
    )


async def handle_login_post(request: web.Request) -> web.Response:
    data = await request.post()
    pwd  = str(data.get("password", ""))
    # Constant-time comparison via hash
    if (hashlib.sha256(pwd.encode()).hexdigest()
            != hashlib.sha256(ZARA_PASSWORD.encode()).hexdigest()):
        html = _LOGIN_HTML.replace(
            "__ERROR__", '<div class="error">Incorrect password</div>'
        )
        return web.Response(text=html, content_type="text/html", status=401)
    token = _new_session()
    resp  = web.HTTPFound("/")
    resp.set_cookie("zara_session", token, max_age=SESSION_TTL,
                    httponly=True, samesite="Lax")
    return resp


async def handle_logout(request: web.Request) -> web.Response:
    token = request.cookies.get("zara_session")
    if token:
        _sessions.pop(token, None)
    resp = web.HTTPFound("/login")
    resp.del_cookie("zara_session")
    return resp


async def handle_dashboard(request: web.Request) -> web.Response:
    return web.Response(text=_render_dashboard(), content_type="text/html")


async def handle_sw(request: web.Request) -> web.Response:
    return web.Response(
        text=_SW_JS,
        content_type="application/javascript",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Service-Worker-Allowed": "/",
        },
    )


async def handle_manifest(request: web.Request) -> web.Response:
    return web.json_response(_MANIFEST)

# Only these may be served from the fonts directory. An allowlist rather than
# joining the request path onto a directory: the latter is one ".." away from
# handing out arbitrary files.
_FONT_FILES = frozenset({
    "Outfit-latin.woff2", "Outfit-latin-ext.woff2",
    "FiraCode-latin.woff2", "FiraCode-latin-ext.woff2",
    "OFL-Outfit.txt", "OFL-FiraCode.txt",
})
_FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"


async def handle_fonts_css(request: web.Request) -> web.Response:
    return web.Response(
        text=_FONTS_CSS,
        content_type="text/css",
        headers={"Cache-Control": "max-age=86400"},
    )


async def handle_font_file(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "")
    if name not in _FONT_FILES:
        return web.Response(text="not found", status=404)
    path = _FONT_DIR / name
    if not path.is_file():
        return web.Response(text="not found", status=404)
    return web.FileResponse(path, headers={
        # Python's mimetypes table has no .woff2 entry, so without this the
        # font goes out as application/octet-stream.
        "Content-Type": "font/woff2" if name.endswith(".woff2") else "text/plain",
        # A year: the filename changes if the font ever does.
        "Cache-Control": "public, max-age=31536000, immutable",
    })


async def handle_icon(request: web.Request) -> web.Response:
    return web.Response(
        body=base64.b64decode(_ICON_PNG_B64),
        content_type="image/png",
        headers={"Cache-Control": "max-age=86400"},
    )


async def handle_ping(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "alive",
        "time":   datetime.now().isoformat(),
        "mode":   _mode_state["mode"],
    })
