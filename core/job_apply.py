"""core/job_apply.py — the three things Owner needs *around* a job posting:
should I apply, what do I send, and what will they ask me.

core/resume_tailor already turns a posting into a tailored PDF. This is the
rest of the loop:

    job_fit(...)         should I even apply, and where am I weak
    cover_letter(...)    the letter that goes with the PDF
    interview_prep(...)  STAR answers + what they'll probe + what to ask back

The scoring rubric is adapted from MadsLorentzen/ai-job-search (MIT), reworked
for Owner: no citizenship gate (he's applying in India, where he's a citizen),
a fresher-calibrated experience scale, and City/remote as the location gate.

**Same rule as resume_tailor: it re-angles, it never invents.** Every one of
these ends up in front of an employer, so the resume text is the only source of
facts about Owner. A cover letter claiming a project he never built is worse
than no cover letter, and unlike a tailored PDF he may not re-read it closely
before sending. Where the model has no fact to stand on, it is told to say so
rather than fill the gap.
"""
from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

_RESUME_PATH = os.path.expanduser("~/resume/current_resume.txt")
_MAX_JD = 6000


def _resume_text() -> str:
    with open(_RESUME_PATH, "r", encoding="utf-8") as fh:
        return fh.read().strip()


def _jd_text(source: str) -> str:
    """Accept either a posting URL or the pasted text of one.

    Owner forwards both — a Naukri/LinkedIn link from the job-scan workflows,
    or a screenshot he's already OCR'd into text. Guessing wrong is cheap to
    avoid: anything starting with http is a link.
    """
    src = (source or "").strip()
    if not src:
        raise ValueError("no job posting given")
    if src.lower().startswith(("http://", "https://")):
        from core.resume_tailor import fetch_jd
        return fetch_jd(src)
    return src[:_MAX_JD]


def _llm(prompt: str, *, temperature: float = 0.3, num_ctx: int = 16384) -> str:
    """Prose completion. resume_tailor._llm pins format=json, which is right
    for structured overrides and wrong for a cover letter."""
    import requests
    from core.config import MODEL, OLLAMA_URL
    r = requests.post(OLLAMA_URL, timeout=240, json={
        "model": MODEL, "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    out = (r.json().get("message", {}) or {}).get("content", "") or ""
    return _strip_think(out).strip()


def _strip_think(text: str) -> str:
    """qwen-family models still emit <think> blocks; they must never reach a
    cover letter. See the qwen3-thinking notes — the patches were reverted, so
    stripping at the output is the remaining defence."""
    return re.sub(r"(?is)<think>.*?</think>", "", text or "")


_FIT_PROMPT = """You are screening ONE job posting for Owner. Be blunt: he has
limited time and applying to a bad-fit role costs him more than skipping it.

RESUME (the ONLY facts you may use about Owner):
{resume}

JOB POSTING:
{jd}

Score each dimension 0-100. He is a final-year CS student / fresher with four
internships, so calibrate Experience against *entry-level and internship*
expectations, not against a senior hire.

1. Technical Skills  - do the required skills appear in his resume?
2. Experience        - does his internship/project history match what they want?
3. Career Alignment  - does this build toward AI/ML engineering?
4. Location          - PASS if City/Delhi-NCR, remote, or hybrid-NCR.
                       FLAG if it needs relocation. FAIL if onsite in another
                       country or it requires experience he cannot have yet.
5. Realism           - would they actually interview a fresher for this? A
                       posting asking 5+ years is a low score no matter how
                       well the skills line up.

Output EXACTLY this markdown, nothing before or after:

**{{Role}} @ {{Company}}**

| Dimension | Score | Note |
|---|---|---|
| Technical | XX | ... |
| Experience | XX | ... |
| Career fit | XX | ... |
| Location | PASS/FLAG/FAIL | ... |
| Realism | XX | ... |

**Overall: XX/100 — {{Strong fit / Good fit / Worth a shot / Skip}}**

✅ **Your edge:** two or three bullets, each naming a SPECIFIC thing from his
resume that this posting asks for.

⚠️ **Gaps:** two or three bullets. Name the missing skill plainly.

🎯 **Verdict:** one or two sentences. If it's a skip, say so directly.

Rules:
- Use ONLY skills and experience present in the resume above. Never credit him
  with something he does not have.
- If the posting text is too thin to judge a dimension, write "unclear from
  posting" in the note rather than guessing a score above 50.
"""


def job_fit(source: str) -> str:
    """Score a posting against Owner's resume. `source` is a URL or JD text."""
    jd = _jd_text(source)
    if len(jd) < 120:
        return ("❌ That posting came back nearly empty — the site probably "
                "needs a login. Paste the description text instead.")
    out = _llm(_FIT_PROMPT.format(resume=_resume_text(), jd=jd), temperature=0.2)
    return out or "❌ fit check produced nothing"


_COVER_PROMPT = """Write Owner's cover letter for this ONE role.

RESUME (the ONLY facts you may use about Owner):
{resume}

JOB POSTING:
{jd}

Hard rules:
- Every claim must trace to the resume. Do not invent projects, employers,
  metrics, or a graduation date.
- Do not restate the resume line by line. Pick the TWO most relevant things and
  connect them to what this posting actually asks for.
- He is a fresher. Do not write as if he has years of industry experience.
- No "I am writing to express my interest". No "I believe I would be a great
  fit". No filler that any candidate could have written.
- If he lacks something central to the role, acknowledge it in one short clause
  and move on. Do not pretend it isn't there and do not grovel.

Style: {tone}. 200-280 words. Plain confident English, Indian business-email
register, no Hinglish. Start "Dear Hiring Manager," unless the posting names a
person. End "Best regards,\\nOwner".

Output the letter only — no preamble, no notes, no subject line.
"""


def cover_letter(source: str, tone: str = "direct and specific") -> str:
    """A cover letter for one posting, grounded strictly in the resume."""
    jd = _jd_text(source)
    if len(jd) < 120:
        return ("❌ That posting came back nearly empty — paste the description "
                "text and I'll write against it.")
    out = _llm(_COVER_PROMPT.format(resume=_resume_text(), jd=jd, tone=tone),
               temperature=0.4)
    return out or "❌ cover letter produced nothing"


_PREP_PROMPT = """Prepare Owner for an interview for this ONE role.

RESUME (the ONLY facts you may use about Owner):
{resume}

JOB POSTING:
{jd}

Output EXACTLY these four sections:

**🎯 What they'll dig into**
Three or four bullets: the specific things in THIS posting they are most likely
to probe, and for each, the resume item he should answer from.

**⭐ Your STAR answers**
Three STAR blocks built from REAL projects/internships in his resume. Format:
*<project> — <competency it proves>*
S/T: ... A: ... R: ...
Use the actual numbers from the resume where they exist (mAP, latency, accuracy).
Never invent a metric.

**⚠️ Where they'll push**
Two or three likely hard questions given the gaps between his resume and this
posting, each with a one-or-two-sentence honest answer that bridges to adjacent
experience. No bluffing — an answer that overclaims fails the interview harder
than admitting a gap.

**❓ Ask them**
Three questions specific to THIS company/role, not generic ones.
"""


def interview_prep(source: str) -> str:
    """STAR bank + likely probes + questions to ask, for one posting."""
    jd = _jd_text(source)
    if len(jd) < 120:
        return ("❌ That posting came back nearly empty — paste the description "
                "text and I'll prep against it.")
    out = _llm(_PREP_PROMPT.format(resume=_resume_text(), jd=jd), temperature=0.3)
    return out or "❌ interview prep produced nothing"


# ---------------------------------------------------------------------------
# gateway skills
# ---------------------------------------------------------------------------
# Each of these does one blocking LLM call plus maybe an HTTP fetch, so they go
# to a thread — the gateway runs them on the same loop that serves Telegram.

import asyncio  # noqa: E402  (only the skill wrappers need it)


def _source_of(args) -> str:
    return (args.get("url") or args.get("text") or "").strip()


async def job_fit_fn(args, *, ctx=None):
    src = _source_of(args)
    if not src:
        return "❌ give me the posting — a link or the pasted text"
    try:
        return await asyncio.to_thread(job_fit, src)
    except Exception as e:  # noqa: BLE001
        logger.exception("job_fit failed")
        return f"❌ couldn't score that posting: {e}"


async def cover_letter_fn(args, *, ctx=None):
    src = _source_of(args)
    if not src:
        return "❌ give me the posting — a link or the pasted text"
    tone = (args.get("tone") or "direct and specific").strip()
    try:
        return await asyncio.to_thread(cover_letter, src, tone)
    except Exception as e:  # noqa: BLE001
        logger.exception("cover_letter failed")
        return f"❌ couldn't write that cover letter: {e}"


async def interview_prep_fn(args, *, ctx=None):
    src = _source_of(args)
    if not src:
        return "❌ give me the posting — a link or the pasted text"
    try:
        return await asyncio.to_thread(interview_prep, src)
    except Exception as e:  # noqa: BLE001
        logger.exception("interview_prep failed")
        return f"❌ couldn't prep for that one: {e}"
