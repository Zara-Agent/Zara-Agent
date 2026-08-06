"""core/resume_edit.py — apply a free-text edit to resume.json and rebuild.

Why this exists: the always-on ``update_latex_resume`` skill promised
"change X to Y in my resume" and fired the n8n workflow ``resume-update``
-- which does not exist in n8n and never has. Every such request failed
with `no workflow named 'resume-update'`, so on 2026-08-06 a one-word date
change ("Present" -> "July 2026") fell through to download_media, then to a
recruiter sub-agent with no editing tools.

The resume is DATA (.agent_data/resume.json), rendered by core.resume_latex.
So an edit is a patch to that JSON, not a patch to LaTeX.

Safety posture is copied from core.resume_tailor: the LLM only PROPOSES a
structured patch; this module applies it deterministically and refuses
anything it cannot verify. The model never writes resume.json directly --
it cannot invent a job, and a patch it can't pin to exactly one entry is
rejected rather than guessed at.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Sections that hold a list of entry dicts (as opposed to scalars like
# `summary` or the `skills` matrix).
_LIST_SECTIONS = ("experience", "projects", "education", "open_source")

# Scalar fields a patch may set directly.
_SCALAR_FIELDS = ("name", "email", "phone", "location", "linkedin",
                  "github", "summary")

_MAX_VALUE_LEN = 600

_PROMPT = """You are editing Owner's resume, which is JSON.

His instruction: {instruction}

The resume JSON is:
{resume}

Return ONLY JSON of this shape:
{{"edits": [
  {{"section": "<experience|projects|education|open_source>",
   "match": {{"<field>": "<distinctive existing substring>"}},
   "field": "<field to change>",
   "value": "<new value>"}}
]}}

For a top-level scalar (name/email/phone/location/linkedin/github/summary)
use {{"section": "", "match": {{}}, "field": "summary", "value": "..."}}.

Rules:
- Only describe what the instruction actually asks to change. No other edits.
- `match` must identify EXACTLY ONE existing entry. Use a distinctive
  existing substring (an org or title), copied verbatim from the JSON.
- `field` must already exist on that entry. Never invent new fields,
  entries, jobs, dates, or achievements.
- If the instruction is unclear or you cannot pin it to one entry, return
  {{"edits": []}}.
"""


class EditError(Exception):
    """A patch that could not be applied safely."""


def _llm(prompt: str) -> str:
    """Same call shape as core.resume_tailor._llm (json-mode, local ollama)."""
    import requests
    from core.config import MODEL, OLLAMA_URL
    body = {"model": MODEL, "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}]}
    url = OLLAMA_URL.rstrip("/")
    if not url.endswith("/api/chat"):
        url = url + "/api/chat"
    r = requests.post(url, json=body, timeout=180)
    r.raise_for_status()
    data = r.json()
    return (data.get("message") or {}).get("content", "") or ""


def _parse(raw: str) -> dict:
    import re
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise EditError("could not parse the edit plan")
        return json.loads(m.group(0))


def _find_one(entries: list, match: dict) -> int:
    """Index of the single entry matching every key in `match`, else raise.

    Substring + case-insensitive, because the model quotes an org or title
    fragment rather than the whole field. Ambiguity is an error, never a
    guess: picking the "first" match would silently edit the wrong job.
    """
    hits = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            continue
        if all(str(v).strip().lower() in str(e.get(k, "")).strip().lower()
               for k, v in match.items()):
            hits.append(i)
    if not hits:
        raise EditError(f"no resume entry matches {match}")
    if len(hits) > 1:
        raise EditError(
            f"{match} matches {len(hits)} entries — too ambiguous to edit safely")
    return hits[0]


def plan_edits(instruction: str, resume: dict) -> list[dict]:
    """Ask the model for a patch. Returns a (possibly empty) list of edits."""
    raw = _llm(_PROMPT.format(instruction=instruction,
                              resume=json.dumps(resume, ensure_ascii=False)))
    out = _parse(raw)
    edits = out.get("edits") or []
    if not isinstance(edits, list):
        raise EditError("edit plan was not a list")
    return edits


def apply_edits(resume: dict, edits: list[dict]) -> tuple[dict, list[str]]:
    """Apply edits to a COPY of resume. Returns (new_resume, descriptions).

    Every edit must name an existing field on an existing entry. This is the
    line the model cannot cross: it may re-word what is there, never add a
    role or a date that Owner did not have.
    """
    import copy
    data = copy.deepcopy(resume)
    done: list[str] = []
    for ed in edits:
        if not isinstance(ed, dict):
            raise EditError(f"bad edit: {ed!r}")
        section = (ed.get("section") or "").strip()
        field = (ed.get("field") or "").strip()
        value = ed.get("value")
        if not isinstance(value, str) or not value.strip():
            raise EditError(f"edit for {field!r} had no text value")
        if len(value) > _MAX_VALUE_LEN:
            raise EditError(f"new value for {field!r} is implausibly long")

        if not section:  # top-level scalar
            if field not in _SCALAR_FIELDS:
                raise EditError(f"{field!r} is not an editable resume field")
            before = data.get(field, "")
            data[field] = value
            done.append(f"{field}: {before!r} → {value!r}")
            continue

        if section not in _LIST_SECTIONS:
            raise EditError(f"{section!r} is not an editable section")
        entries = data.get(section)
        if not isinstance(entries, list):
            raise EditError(f"section {section!r} is missing from the resume")
        idx = _find_one(entries, ed.get("match") or {})
        entry = entries[idx]
        if field not in entry:
            raise EditError(
                f"{field!r} does not exist on that {section} entry "
                f"(fields: {sorted(entry)})")
        before = entry[field]
        entry[field] = value
        label = entry.get("org") or entry.get("title") or f"{section}[{idx}]"
        done.append(f"{label} — {field}: {before!r} → {value!r}")
    return data, done


def _changed_paths(a: dict, b: dict) -> list[str]:
    """Every leaf path that differs between two resumes."""
    out: list[str] = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in set(x) | set(y):
                walk(x.get(k), y.get(k), f"{path}.{k}" if path else str(k))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{path}[len {len(x)}→{len(y)}]")
                return
            for i, (xi, yi) in enumerate(zip(x, y)):
                walk(xi, yi, f"{path}[{i}]")
        elif x != y:
            out.append(path)

    walk(a, b, "")
    return out


def edit_resume(instruction: str, *, dry_run: bool = False) -> dict:
    """Patch resume.json from a free-text instruction and rebuild the PDF.

    Returns {ok, changes, pdf, error}. Writes a timestamped backup of
    resume.json before touching it -- this file is the single source for
    every resume Zara sends, so a bad edit must always be recoverable.
    """
    from core.resume_build import load as _load, _data_path
    from core import resume_latex

    instruction = (instruction or "").strip()
    if not instruction:
        return {"ok": False, "error": "no instruction given"}

    resume = _load()
    try:
        edits = plan_edits(instruction, resume)
    except Exception as e:
        logger.warning("resume_edit: planning failed: %s", e)
        return {"ok": False, "error": f"couldn't work out the edit: {e}"}

    if not edits:
        return {"ok": False, "error": (
            "couldn't pin that to one specific line in the resume — "
            "say which role or section to change")}

    try:
        new_resume, done = apply_edits(resume, edits)
    except EditError as e:
        return {"ok": False, "error": str(e)}

    touched = _changed_paths(resume, new_resume)
    if not touched:
        return {"ok": False, "error": "that change was already in place"}
    # An edit plan of N edits must not ripple into unrelated fields; if the
    # model tried to rewrite the whole document, refuse rather than ship it.
    if len(touched) > len(edits):
        logger.warning("resume_edit: plan touched %s paths for %d edits: %s",
                       len(touched), len(edits), touched)
        return {"ok": False, "error": (
            f"that would have changed {len(touched)} things across the resume, "
            f"not {len(edits)} — refusing")}

    if dry_run:
        return {"ok": True, "changes": done, "pdf": None, "dry_run": True}

    path = Path(_data_path())
    backup = path.with_suffix(f".json.bak-{time.strftime('%Y%m%d_%H%M%S')}")
    try:
        shutil.copy2(path, backup)
    except Exception:
        logger.warning("resume_edit: could not back up %s", path, exc_info=True)

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(new_resume, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)
    logger.info("resume_edit: applied %d edit(s), backup at %s", len(done), backup)

    try:
        pdf = resume_latex.build()
    except Exception as e:
        # Roll back: a resume.json that cannot render is worse than no edit,
        # because every later build_resume/tailor_resume would fail too.
        try:
            shutil.copy2(backup, path)
            logger.warning("resume_edit: rebuild failed, rolled back to %s", backup)
        except Exception:
            logger.exception("resume_edit: ROLLBACK FAILED — resume.json may be bad")
        return {"ok": False, "error": f"edit applied but the PDF wouldn't build ({e}); rolled back"}

    return {"ok": True, "changes": done, "pdf": pdf, "backup": str(backup)}
