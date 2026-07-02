"""tools/resume_tools.py — Zara tools over core/resume_build.py.

Owner evolves his resume from chat ("add my phone", "add this LangChain
PR"), Zara patches resume.json and re-renders the one-page PDF, then
sends it to the chat.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_SIMPLE_FIELDS = {"phone", "email", "location", "summary", "linkedin", "github", "name"}


async def _send_pdf(ctx, path: str, note: str) -> str:
    if ctx is None or getattr(ctx, "chat_id", None) is None:
        return f"{note}\n\nPDF: {path}"
    try:
        import importlib
        client = getattr(importlib.import_module("legacy.agent"),
                         "telethon_client", None)
        if client is None:
            return f"{note}\n\nPDF: {path}"
        await client.send_file(ctx.chat_id, path,
                               caption="📄 Owner_Resume.pdf")
        return note + " (sent above 📄)"
    except Exception as e:
        return f"{note}\n\n[built at {path} but send failed: {type(e).__name__}: {e}]"


async def build_resume_fn(args, *, ctx):
    """Regenerate the resume PDF from the stored data and send it."""
    from core.resume_build import build
    try:
        path = build()
    except Exception as e:
        return f"[error] couldn't build the resume: {e}"
    return await _send_pdf(ctx, path, "Rebuilt your resume.")


async def update_resume_fn(args, *, ctx):
    """Update one field of the resume and rebuild.

    field: phone | email | location | summary | linkedin | github | name
           (set value), OR 'open_source' (value is appended as a new
           Open Source bullet, e.g. a merged PR line).
    """
    from core.resume_build import load, save, build
    field = str(args.get("field", "")).strip().lower()
    value = str(args.get("value", "")).strip()
    if not field or not value:
        return "[error] need both 'field' and 'value'"
    d = load()
    if not d:
        return "[error] resume data missing"
    if field in _SIMPLE_FIELDS:
        d[field] = value
        what = f"set {field}"
    elif field in ("open_source", "opensource", "oss", "pr"):
        d.setdefault("open_source", []).append(value)
        what = "added an Open Source entry"
    else:
        return (f"[error] don't know field {field!r}. Use one of: "
                f"{', '.join(sorted(_SIMPLE_FIELDS))}, open_source")
    save(d)
    try:
        path = build()
    except Exception as e:
        return f"[error] saved the change but rebuild failed: {e}"
    return await _send_pdf(ctx, path, f"Updated your resume ({what}).")
