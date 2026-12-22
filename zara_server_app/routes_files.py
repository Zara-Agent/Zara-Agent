"""Routes: tokenised download and preview links."""

from aiohttp import web


async def handle_download(request: web.Request) -> web.Response:
    """Serve a file by its download token (share_file / filelinks).

    The token in the URL is the secret — bypasses the login wall (see
    auth_middleware). filelinks.resolve validates the token + expiry and
    refuses sensitive paths. Streamed as an attachment so phones download
    it rather than rendering it inline.
    """
    token = request.match_info.get("token", "")
    try:
        from core import filelinks
        path = filelinks.resolve(token)
    except Exception as e:  # noqa: BLE001
        return web.Response(text=f"download error: {e}", status=500)
    if path is None:
        return web.Response(text="link expired or not found", status=404)
    return web.FileResponse(
        path,
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


async def handle_preview(request: web.Request) -> web.Response:
    """Render a file by its token instead of downloading it.

    Same token store and same expiry as /dl/, but served INLINE so an agent's
    .html/.svg/.png artifact opens in the browser. A download link for an
    HTML page is useless on a phone: it saves a file the user cannot then
    open, which is why every generated page previously arrived un-viewable.

    Inline is a bigger capability than attachment — the browser executes what
    it is given — so the type must be on filelinks' deliberate allowlist.
    Anything else falls back to a download rather than being rendered.
    """
    token = request.match_info.get("token", "")
    try:
        from core import filelinks
        path = filelinks.resolve(token)
    except Exception as e:  # noqa: BLE001
        return web.Response(text=f"preview error: {e}", status=500)
    if path is None:
        return web.Response(text="link expired or not found", status=404)
    ctype = None
    try:
        from core import filelinks as _fl
        ctype = _fl.content_type_for(path)
    except Exception:  # noqa: BLE001
        ctype = None
    if not ctype:
        return web.FileResponse(
            path,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'})
    return web.FileResponse(path, headers={
        "Content-Type": ctype,
        "Content-Disposition": f'inline; filename="{path.name}"',
        # Draft artifacts change between runs; a cached old build looks like
        # the agent did nothing.
        "Cache-Control": "no-store",
        # It is our own generated page, but it is reachable over the public
        # tunnel by anyone holding the token, so keep it from being framed.
        "X-Frame-Options": "SAMEORIGIN",
    })
