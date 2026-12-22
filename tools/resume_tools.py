"""tools/resume_tools.py — Zara tools over core/resume_build.py.

Owner evolves his resume from chat ("add my phone", "add this LangChain
PR"), Zara patches resume.json and re-renders the one-page PDF, then
sends it to the chat.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_SIMPLE_FIELDS = {"phone", "email", "location", "summary", "linkedin", "github", "name"}


async def _send_pdf(ctx, path: str, note: str) -> str:
    if ctx is None or getattr(ctx, "chat_id", None) is None:
        return f"{note}\n\nPDF: {path}"
    try:
        import importlib
        client = getattr(importlib.import_module("core.android_agent"),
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


# n8n owns the resume-tailoring flow ("Resume Tailor" workflow); this just
# hands it the job. n8n calls back into webhook.py:/resume/tailor, which
# compiles the PDF and sends it here — so the file arrives on its own.
N8N_TAILOR_URL = os.environ.get(
    "N8N_RESUME_WEBHOOK", "http://192.168.0.2:5678/webhook/resume-tailor")


async def tailor_resume_fn(args, *, ctx):
    """Tailor Owner's resume to one job link / description and send the PDF.

    Never applies to the job — it only produces a resume for Owner to send.
    """
    job_url = (args.get("job_url") or args.get("url") or "").strip()
    jd_text = (args.get("jd_text") or args.get("description") or "").strip()
    title = (args.get("title") or "").strip()
    if not job_url and not jd_text:
        return "[error] give me the job link (or paste the description)"

    payload = {"job_url": job_url, "jd_text": jd_text, "title": title}

    async def _run():
        import asyncio
        import requests
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: requests.post(
                N8N_TAILOR_URL, json=payload, timeout=240))
        except Exception as e:  # noqa: BLE001
            logger.warning("tailor_resume: n8n call failed: %s", e)

    # ~35s (fetch + LLM + up to three LaTeX passes) is far longer than a tool
    # round should block, and n8n delivers the PDF itself, so let it run.
    import asyncio
    asyncio.create_task(_run())
    what = title or job_url or "that role"
    return (f"Tailoring your resume for {what} — the PDF will land here in "
            f"about half a minute. You apply yourself; I never submit anything.")
