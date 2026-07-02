"""tools/career_tools.py — apply-assist + interview prep for Owner.

Both read his resume data (core/resume_build.load) for candidate context
and a job — either by id from the discovery pipeline (jobs.db) or pasted
text — then have gemma draft materials. NOTHING is auto-sent anywhere;
these produce drafts for Owner to review (Career-Ops rule).
"""
from __future__ import annotations

import json
import logging
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


def _candidate_ctx() -> str:
    try:
        from core.resume_build import load
        d = load()
    except Exception:
        d = {}
    if not d:
        return "Owner, fresher AI/ML engineer."
    skills = "; ".join(f"{k}: {v}" for k, v in d.get("skills", []))
    exp = " | ".join(f"{e['title']} @ {e.get('org','')}"
                     for e in d.get("experience", []))
    projs = " | ".join(p["title"] for p in d.get("projects", []))
    return (f"Name: {d.get('name')}\nSummary: {d.get('summary','')}\n"
            f"Skills: {skills}\nExperience: {exp}\nProjects: {projs}")


def _resolve_job(args) -> str | None:
    """Job description from a pasted 'job' string or a pipeline id/name."""
    txt = (args.get("job") or "").strip()
    if len(txt) > 40:  # looks like a pasted JD
        return txt
    ref = txt or str(args.get("job_id", "")).strip()
    if not ref:
        # fall back to the top current match
        try:
            from core.job_pipeline import shortlist
            top = shortlist(1, mark=False)
            if top:
                j = top[0]
                return f"{j['title']} at {j['company']} ({j['location']}) — {j['url']}"
        except Exception:
            pass
        return None
    try:
        import sqlite3
        from core.config import DATA_DIR
        from pathlib import Path
        c = sqlite3.connect(Path(DATA_DIR) / "jobs.db")
        row = c.execute(
            "SELECT title,company,location,url,tags FROM jobs"
            " WHERE id=? OR title LIKE ? LIMIT 1",
            (ref, f"%{ref}%")).fetchone()
        if row:
            return (f"{row[0]} at {row[1]} ({row[2]}) — {row[3]}\n"
                    f"tags: {row[4]}")
    except Exception:
        pass
    return ref


def _ask_gemma(system: str, user: str, max_tokens: int = 900) -> str:
    from core.config import OLLAMA_URL, MODEL
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": 0.6, "num_predict": max_tokens},
    }).encode("utf-8")
    req = Request(OLLAMA_URL, data=payload,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=150) as r:
        body = json.loads(r.read().decode("utf-8"))
    return (body.get("message", {}) or {}).get("content", "").strip()


def draft_application_fn(args, *, ctx):
    """Draft a tailored cover-letter angle + 'why I fit' paragraph for a
    job. Pass job='<pasted JD>' or job_id=<pipeline id>; defaults to the
    top current match. Draft only — Owner reviews and sends."""
    job = _resolve_job(args)
    if not job:
        return ("[no job] paste a job description or give a job id "
                "(see the job matches in your briefing).")
    try:
        out = _ask_gemma(
            "You are Myra, Owner's recruiter. Write honest, specific, "
            "non-generic application material for a FRESHER. No cliches "
            "('team player', 'passionate'), no invented experience. Ground "
            "every claim in the candidate context.",
            f"CANDIDATE:\n{_candidate_ctx()}\n\nJOB:\n{job}\n\n"
            "Write: (1) a 120-150 word cover-letter body tailored to THIS "
            "job, and (2) a 2-3 sentence 'why I'm a fit' blurb for the "
            "application form. Be concrete about which of his projects/skills "
            "map to the role.")
        return out or "[error] empty draft — try again."
    except Exception as e:
        return f"[error] draft failed: {e}"


def interview_prep_fn(args, *, ctx):
    """Generate likely interview questions + brief prep notes for a job.
    Pass job='<pasted JD>' or job_id; defaults to the top current match."""
    job = _resolve_job(args)
    if not job:
        return ("[no job] paste a job description or give a job id.")
    try:
        out = _ask_gemma(
            "You are Owner's interview coach. Be practical and specific to "
            "the role and to a fresher candidate.",
            f"CANDIDATE:\n{_candidate_ctx()}\n\nJOB:\n{job}\n\n"
            "List the 8 most likely interview questions for THIS role "
            "(mix technical + behavioural), and for each add a one-line hint "
            "on how Owner should answer using his actual background.")
        return out or "[error] empty — try again."
    except Exception as e:
        return f"[error] prep failed: {e}"
