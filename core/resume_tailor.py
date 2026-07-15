"""core/resume_tailor.py — job description in, resume tailored to it out.

Owner sends a job link (or the Job Scan pipeline finds one); this re-angles his
stored resume at that specific role and renders a PDF via core/resume_latex.

**It re-emphasises, it never invents.** Tailoring a resume is one keystroke away
from lying on it: the model may reorder, reword and re-prioritise what is
already in resume.json, and nothing else. New employers, titles, dates, degrees
or skills are rejected below, not merely discouraged in the prompt — Owner is a
fresher and an honest resume is the whole strategy (see the job-hunt notes).

Nothing here applies to anything. It produces a PDF; Owner applies himself.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

_MAX_JD = 6000


def fetch_jd(url: str) -> str:
    """Pull the visible text of a job posting."""
    import requests
    r = requests.get(url, timeout=25, headers={
        "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120 Safari/537.36"})
    r.raise_for_status()
    html = r.text
    # Drop the parts that are never the description, then strip tags. A real
    # parser would be nicer but bs4/lxml aren't guaranteed here and the LLM
    # tolerates rough text fine.
    html = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;?", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()[:_MAX_JD]


_PROMPT = """You are tailoring Owner's resume for ONE specific job.

RESUME (the ONLY facts you may use):
{resume}

JOB DESCRIPTION:
{jd}

Re-angle the resume at this job. You MAY:
- rewrite the summary to speak to this role (2-3 sentences, first person implied, no "I")
- reorder experience/projects so the most relevant come first
- reword existing bullets to surface the skills this job asks for
- reorder the skills rows so relevant ones lead

You MUST NOT:
- invent or add any employer, title, date, degree, project, tool or skill that
  is not already in the resume above
- change any employer name, job title, or date
- claim years of experience Owner does not have (he is a final-year student)

Reply with ONLY a JSON object, no prose, no code fence:
{{"summary": "...",
  "skills": [["Label","value"], ...],
  "experience": [{{"title":"...","org":"...","dates":"...","bullets":["..."]}}],
  "projects": [{{"title":"...","stack":"...","bullets":["..."]}}],
  "match_notes": "one line: why he fits, and the biggest gap, honestly"}}
Include only the keys you actually changed."""


def _llm(prompt: str) -> str:
    import requests
    from core.config import MODEL, OLLAMA_URL
    r = requests.post(OLLAMA_URL, timeout=180, json={
        "model": MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0.3, "num_ctx": 16384},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return (r.json().get("message", {}) or {}).get("content", "") or ""


def _parse(raw: str) -> dict:
    raw = re.sub(r"^\s*```(?:json)?|```\s*$", "", (raw or "").strip())
    try:
        out = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError(f"model did not return JSON: {raw[:200]}")
        out = json.loads(m.group(0))
    return out if isinstance(out, dict) else {}


def _verify(overrides: dict, resume: dict) -> dict:
    """Drop anything the model invented. The prompt asks it not to; this is
    what makes it true. An LLM that hallucinates a job Owner never had would
    otherwise go straight onto a resume he sends to an employer."""
    safe: dict = {}

    if isinstance(overrides.get("summary"), str) and overrides["summary"].strip():
        safe["summary"] = overrides["summary"].strip()

    if isinstance(overrides.get("skills"), list):
        allowed = {str(r[1]).strip().lower()
                   for r in resume.get("skills", [])
                   if isinstance(r, (list, tuple)) and len(r) >= 2}
        rows = [r for r in overrides["skills"]
                if isinstance(r, (list, tuple)) and len(r) >= 2
                and str(r[1]).strip().lower() in allowed]
        if len(rows) == len(resume.get("skills", [])):
            safe["skills"] = [list(r) for r in rows]      # reorder only
        elif rows:
            logger.warning("tailor: skills rows altered, keeping the original")

    for key, ident in (("experience", ("title", "org", "dates")),
                       ("projects", ("title",))):
        items = overrides.get(key)
        if not isinstance(items, list) or not items:
            continue
        originals = {tuple(str(o.get(f, "")).strip() for f in ident): o
                     for o in resume.get(key, [])}
        kept = []
        for it in items:
            if not isinstance(it, dict):
                continue
            sig = tuple(str(it.get(f, "")).strip() for f in ident)
            if sig not in originals:
                logger.warning("tailor: dropped invented %s entry %r", key, sig)
                continue
            merged = dict(originals[sig])          # identity fields stay canonical
            bullets = it.get("bullets")
            if isinstance(bullets, list) and bullets:
                merged["bullets"] = [str(b) for b in bullets if str(b).strip()]
            kept.append(merged)
        # every original must survive — reordering is fine, quiet deletion isn't
        if len(kept) == len(resume.get(key, [])):
            safe[key] = kept
        elif kept:
            logger.warning("tailor: %s lost entries (%d -> %d), keeping original",
                           key, len(resume.get(key, [])), len(kept))
    return safe


def tailor(jd_text: str, resume: dict | None = None) -> tuple[dict, str]:
    """(verified overrides, match_notes) for this JD."""
    from core.resume_latex import load
    resume = resume or load()
    raw = _llm(_PROMPT.format(resume=json.dumps(resume, ensure_ascii=False),
                              jd=jd_text[:_MAX_JD]))
    parsed = _parse(raw)
    notes = str(parsed.get("match_notes", "") or "").strip()
    return _verify(parsed, resume), notes


def tailor_and_build(*, jd_text: str = "", job_url: str = "",
                     title: str = "", out_path: str | None = None) -> dict:
    """job link or JD text -> {pdf, notes, tailored}. Never applies.

    Every failure still returns a resume. Plenty of job boards block scrapers
    (LinkedIn, Naukri) and the cloud LLM drops out for a day or two at a time
    — if either meant "no PDF and no explanation", the feature would just look
    broken. Owner gets the standard resume and an honest reason instead.
    """
    from core.resume_latex import build
    fetch_note = ""
    if not jd_text and job_url:
        try:
            jd_text = fetch_jd(job_url)
        except Exception as e:                   # noqa: BLE001
            logger.warning("tailor: couldn't fetch %s: %s", job_url, e)
            fetch_note = f"couldn't open the posting ({type(e).__name__})"

    if not (jd_text or "").strip():
        if not title:
            raise ValueError("need jd_text, a fetchable job_url, or a title")
        # The title is a thin brief, but "Junior AI Engineer @ Acme" is still
        # enough to pick which of his real projects to lead with.
        jd_text = f"Job title: {title}"
        fetch_note = (fetch_note or "no description available") + \
                     " — tailored from the job title alone"

    try:
        overrides, notes = tailor(jd_text)
    except Exception as e:                       # noqa: BLE001
        # A failed tailor must still hand him a resume — the generic one.
        logger.warning("tailor failed, falling back to the stored resume: %s", e)
        overrides, notes = {}, f"(tailoring failed: {e} — sent the standard resume)"

    if fetch_note:
        notes = f"({fetch_note}) {notes}".strip()
    return {"pdf": build(overrides or None, out_path),
            "notes": notes, "tailored": bool(overrides)}
