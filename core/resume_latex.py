"""core/resume_latex.py — render resume.json to a typeset one-page PDF via LaTeX.

The sibling of core/resume_build.py (fpdf2). Same data (.agent_data/resume.json),
much better typography, and — unlike the Overleaf-cookie workflows going around —
it compiles locally with tectonic, so there is no session cookie to expire and no
external service in the path.

Tailoring: `render()` takes an optional `overrides` dict from the tailoring step
(a new summary, reordered/rewritten bullets, a skills line to lead with). The
template is ours and the LLM only supplies *content*, never LaTeX — an LLM that
emits raw LaTeX produces a broken document sooner or later.

    tex  = render(load(), overrides={"summary": "...", ...})
    path = compile_pdf(tex)          # -> /tmp/.../Owner_Resume.pdf
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

TECTONIC = os.environ.get("TECTONIC_BIN", "/mnt/tools/tectonic/tectonic")
# Tectonic caches the TeX bundle (~40MB+) on first use. The Pi's SD card has
# ~2GB free, so keep it on the SSD or a compile can fill the root filesystem.
CACHE_DIR = os.environ.get("TECTONIC_CACHE_DIR", "/mnt/tools/tectonic/cache")

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def esc(s) -> str:
    """Escape a value for LaTeX. Resume text is full of & % $ _ (C++, R&D,
    92%, snake_case) — every one of them breaks the document unescaped."""
    if s is None:
        return ""
    out = []
    for ch in str(s):
        out.append(_ESCAPES.get(ch, ch))
    # a lone '>=' etc. reads better as math, but keep it simple and literal
    return "".join(out)


def _link(url: str, label: str | None = None) -> str:
    """A clickable link. The stored values have no scheme (github.com/youruser)."""
    if not url:
        return ""
    href = url if url.startswith(("http://", "https://", "mailto:")) else f"https://{url}"
    return rf"\href{{{esc(href)}}}{{{esc(label or url)}}}"


def load() -> dict:
    """Read resume.json — reuses core.resume_build so there is one source."""
    from core.resume_build import load as _load
    return _load()


def _bullets(items) -> str:
    if not items:
        return ""
    rows = "\n".join(rf"  \item {esc(b)}" for b in items if str(b).strip())
    if not rows:
        return ""
    return ("\\begin{itemize}[leftmargin=1.2em,noitemsep,topsep=1pt]\n"
            f"{rows}\n\\end{{itemize}}")


def _entry(title: str, org: str, dates: str, bullets=None, extra: str = "") -> str:
    head = rf"\textbf{{{esc(title)}}}"
    if org:
        head += rf" \hfill \textit{{{esc(dates)}}}\\" + "\n" + rf"{esc(org)}"
    else:
        head += rf" \hfill \textit{{{esc(dates)}}}"
    body = _bullets(bullets)
    return f"{head}\n\n{extra}{body}\n\\vspace{{3pt}}\n"


def render(data: dict, overrides: dict | None = None, *,
           fontsize: int = 10, margin: float = 1.4) -> str:
    """Build the LaTeX source. `overrides` may replace `summary`, `skills`,
    `experience`, `projects` (same shapes as resume.json) — that's how a
    tailored variant is produced without mutating the stored resume.

    `fontsize`/`margin` are what build() tightens to fit one page."""
    d = dict(data)
    if overrides:
        for k, v in overrides.items():
            if v:
                d[k] = v

    contact = " $\\cdot$ ".join(x for x in [
        esc(d.get("location")),
        _link(f"mailto:{d.get('email')}", d.get("email")) if d.get("email") else "",
        esc(d.get("phone")),
        _link(d.get("linkedin")), _link(d.get("github")),
    ] if x)

    parts = []
    if d.get("summary"):
        parts.append(r"\section*{Summary}" + "\n" + esc(d["summary"]))

    if d.get("skills"):
        rows = []
        for row in d["skills"]:
            # stored as [label, value] pairs; tolerate a plain string too
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                rows.append(rf"\textbf{{{esc(row[0])}}} & {esc(row[1])} \\")
            elif row:
                rows.append(rf" & {esc(row)} \\")
        if rows:
            body = "\n".join(rows)
            parts.append(
                r"\section*{Skills}" + "\n"
                r"\begin{tabularx}{\linewidth}{@{}l X@{}}" + "\n"
                f"{body}\n" + r"\end{tabularx}")

    for key, heading in (("experience", "Experience"), ("projects", "Projects"),
                         ("education", "Education")):
        items = d.get(key) or []
        if not items:
            continue
        blocks = []
        for it in items:
            extra = ""
            if it.get("stack"):
                extra = rf"\textit{{{esc(it['stack'])}}}" + "\n\n"
            note = it.get("note")
            bl = it.get("bullets") or ([note] if note else [])
            blocks.append(_entry(it.get("title", ""), it.get("org", ""),
                                 it.get("dates", ""), bl, extra))
        parts.append(rf"\section*{{{heading}}}" + "\n" + "\n".join(blocks))

    if d.get("open_source"):
        parts.append(r"\section*{Open Source}" + "\n" + _bullets(d["open_source"]))

    if d.get("certifications"):
        parts.append(r"\section*{Certifications and Achievements}" + "\n" + _bullets(d["certifications"]))

    body = "\n\n".join(parts)
    # extarticle, not article: article silently ignores anything but 10/11/12pt,
    # so the shrink loop below would do nothing. extsizes gives us 8pt and 9pt.
    return rf"""\documentclass[{fontsize:d}pt,a4paper]{{extarticle}}
\usepackage[margin={margin:g}cm]{{geometry}}
\usepackage{{enumitem}}
\usepackage{{tabularx}}
\usepackage{{titlesec}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{charter}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
\titleformat{{\section}}{{\large\bfseries}}{{}}{{0pt}}{{}}[\vspace{{-6pt}}\rule{{\linewidth}}{{0.6pt}}]
\titlespacing*{{\section}}{{0pt}}{{6pt}}{{4pt}}
\begin{{document}}
\begin{{center}}
  {{\LARGE\bfseries {esc(d.get('name', ''))}}}\\[3pt]
  {{\small {contact}}}
\end{{center}}
\vspace{{-4pt}}

{body}
\end{{document}}
"""


def compile_pdf(tex: str, out_path: str | None = None) -> str:
    """Compile LaTeX to PDF with tectonic. Returns the PDF path.

    Raises RuntimeError with tectonic's own message on failure — a broken
    document must be loud, never a silently empty PDF.
    """
    if not Path(TECTONIC).exists() and not shutil.which("tectonic"):
        raise RuntimeError(f"tectonic not found at {TECTONIC}")
    binary = TECTONIC if Path(TECTONIC).exists() else "tectonic"

    workdir = Path(tempfile.mkdtemp(prefix="resume-tex-"))
    src = workdir / "resume.tex"
    src.write_text(tex, encoding="utf-8")
    env = {**os.environ, "TECTONIC_CACHE_DIR": CACHE_DIR}
    r = subprocess.run([binary, "-X", "compile", "--outdir", str(workdir), str(src)],
                       capture_output=True, text=True, env=env, timeout=180)
    pdf = workdir / "resume.pdf"
    if r.returncode != 0 or not pdf.exists():
        detail = _first_error(r.stderr or r.stdout)
        raise RuntimeError(f"latex compile failed: {detail}")

    dest = Path(out_path) if out_path else workdir / "Owner_Resume.pdf"
    if dest != pdf:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(pdf), str(dest))
    return str(dest)


def _first_error(log: str) -> str:
    """Pull the useful line out of tectonic's noise."""
    for line in (log or "").splitlines():
        if line.strip().startswith(("error:", "!")):
            return line.strip()[:300]
    return (log or "unknown error").strip()[-300:]


def page_count(pdf_path: str) -> int:
    """Pages in a PDF. Raises if it can't tell — a wrong count silently
    defeats the one-page fit below (scanning the raw bytes for /Type /Page
    reports 0, because tectonic deflates the object streams)."""
    try:
        from pypdf import PdfReader
        return len(PdfReader(pdf_path).pages)
    except ImportError:
        pass
    r = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True)
    m = re.search(r"^Pages:\s+(\d+)", r.stdout or "", re.M)
    if not m:
        raise RuntimeError("cannot determine page count (no pypdf, no pdfinfo)")
    return int(m.group(1))


# Progressively tighter passes. A fresher's resume that runs to two pages reads
# as padding, and resume_build.py (fpdf2) already auto-shrinks — so the LaTeX
# path must too, or it's a regression.
_FITS = ((10, 1.4), (10, 1.2), (9, 1.2), (9, 1.0), (8, 1.0))


def build(overrides: dict | None = None, out_path: str | None = None, *,
          one_page: bool = True) -> str:
    """resume.json (+ tailoring overrides) -> PDF path, shrunk to one page."""
    from core.resume_build import _data_path
    if out_path is None:
        out_path = str(_data_path().with_name("Owner_Resume.pdf"))
    data = load()
    if not one_page:
        return compile_pdf(render(data, overrides), out_path)

    last = None
    for fontsize, margin in _FITS:
        pdf = compile_pdf(render(data, overrides, fontsize=fontsize,
                                 margin=margin), out_path)
        last = pdf
        if page_count(pdf) <= 1:
            logger.info("resume fits one page at %dpt/%.1fcm", fontsize, margin)
            return pdf
    logger.warning("resume still over one page at the tightest setting — "
                   "the content itself needs trimming")
    return last
