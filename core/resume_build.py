"""core/resume_build.py — render Owner's resume from editable JSON to a
one-page PDF with fpdf2 (pure Python, no browser / system deps).

The resume is DATA: .agent_data/resume.json. Zara's build_resume /
update_resume tools let Owner evolve it from chat ("add my phone",
"add this LangChain PR") and regenerate. Layout auto-shrinks to stay
one page. Unicode is normalized to Latin-1 so core fonts render clean
(the >=/~ symbols that broke the old LaTeX version are handled here).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

INK = (26, 26, 26)
MUTED = (74, 74, 74)
LINK = (11, 61, 145)
RULE = (187, 187, 187)


def _data_path() -> Path:
    from core.config import DATA_DIR
    return Path(DATA_DIR) / "resume.json"


def load() -> dict:
    p = _data_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save(data: dict) -> None:
    _data_path().write_text(json.dumps(data, indent=2, ensure_ascii=False),
                            encoding="utf-8")


def _clean(s: str) -> str:
    """Map the Unicode we use to Latin-1-safe glyphs for core fonts."""
    return (str(s)
            .replace("—", "-").replace("–", "-")
            .replace("·", "-").replace("•", "-")
            .replace("’", "'").replace("‘", "'")
            .replace("“", '"').replace("”", '"')
            .replace("≥", ">=").replace("≤", "<=")
            .replace("→", "->").replace("&", "&"))


def build(out_path: str | None = None, scale: float = 1.0) -> str:
    """Render resume.json to a PDF. Returns the output path. Auto-retries
    at a smaller scale if content overflows one page."""
    from fpdf import FPDF

    d = load()
    if not d:
        raise ValueError("resume.json is empty or missing")
    out = out_path or str(_data_path().with_name("Owner_Resume.pdf"))

    pdf = FPDF(format="Letter", unit="pt")
    pdf.set_auto_page_break(False)
    pdf.set_margins(42 * scale, 26 * scale, 42 * scale)
    pdf.add_page()
    W = pdf.w - pdf.l_margin - pdf.r_margin

    def sz(pt): return pt * scale

    def section(title):
        pdf.ln(sz(7))
        pdf.set_font("Times", "B", sz(11))
        pdf.set_text_color(*INK)
        pdf.cell(0, sz(13), _clean(title).upper())
        pdf.ln(sz(13))
        y = pdf.get_y()
        pdf.set_draw_color(*RULE)
        pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
        pdf.ln(sz(3))

    def bullets(items):
        pdf.set_font("Times", "", sz(9.6))
        pdf.set_text_color(*INK)
        for b in items:
            x = pdf.get_x()
            pdf.cell(sz(10), sz(11.5), "-")
            pdf.set_x(x + sz(10))
            pdf.multi_cell(W - sz(10), sz(11.5), _clean(b))
            pdf.set_x(pdf.l_margin)

    # ── header ──
    pdf.set_font("Times", "B", sz(20))
    pdf.set_text_color(*INK)
    pdf.cell(0, sz(24), _clean(d["name"]), align="C")
    pdf.ln(sz(25))
    contact = f"{d.get('email','')}"
    if d.get("phone"):
        contact += f"  -  {d['phone']}"
    contact += f"  -  {d.get('location','')}"
    pdf.set_font("Times", "", sz(9.4))
    pdf.set_text_color(*MUTED)
    pdf.cell(0, sz(12), _clean(contact), align="C")
    pdf.ln(sz(12))
    pdf.set_text_color(*LINK)
    pdf.cell(0, sz(12), _clean(f"{d.get('linkedin','')}   -   {d.get('github','')}"),
             align="C")
    pdf.ln(sz(14))

    # ── summary ──
    if d.get("summary"):
        section("Summary")
        pdf.set_font("Times", "", sz(9.6))
        pdf.set_text_color(*INK)
        pdf.multi_cell(W, sz(11.5), _clean(d["summary"]))

    # ── skills ──
    if d.get("skills"):
        section("Skills")
        kw = sz(112)
        for k, v in d["skills"]:
            y0 = pdf.get_y()
            pdf.set_font("Times", "B", sz(9.6))
            pdf.set_text_color(*INK)
            pdf.set_xy(pdf.l_margin, y0)
            pdf.multi_cell(kw, sz(11.5), _clean(k))
            pdf.set_font("Times", "", sz(9.6))
            pdf.set_xy(pdf.l_margin + kw, y0)
            pdf.multi_cell(W - kw, sz(11.5), _clean(v))
            pdf.set_y(max(pdf.get_y(), y0 + sz(11.5)))
            pdf.ln(sz(1.5))

    def role_block(items, note_key=None):
        for e in items:
            y0 = pdf.get_y()
            pdf.set_font("Times", "B", sz(9.8))
            pdf.set_text_color(*INK)
            pdf.set_xy(pdf.l_margin, y0)
            pdf.cell(W * 0.75, sz(12), _clean(e["title"]))
            pdf.set_font("Times", "", sz(9.2))
            pdf.set_text_color(*MUTED)
            pdf.set_xy(pdf.l_margin + W * 0.75, y0)
            pdf.cell(W * 0.25, sz(12), _clean(e.get("dates", "")), align="R")
            pdf.ln(sz(12))
            if e.get("org"):
                pdf.set_font("Times", "I", sz(9.2))
                pdf.set_text_color(*MUTED)
                pdf.cell(0, sz(11), _clean(e["org"]))
                pdf.ln(sz(11))
            if e.get("bullets"):
                bullets(e["bullets"])
            if e.get("note"):
                pdf.set_font("Times", "", sz(9))
                pdf.set_text_color(*MUTED)
                pdf.multi_cell(W, sz(11), _clean(e["note"]))
            pdf.ln(sz(3))

    if d.get("experience"):
        section("Experience")
        role_block(d["experience"])

    if d.get("open_source"):
        section("Open Source")
        bullets(d["open_source"])

    if d.get("certifications"):
        section("Certifications and Achievements")
        bullets(d["certifications"])

    if d.get("projects"):
        section("Projects")
        for p in d["projects"]:
            pdf.set_font("Times", "B", sz(9.8))
            pdf.set_text_color(*INK)
            x = pdf.get_x()
            pdf.write(sz(12), _clean(p["title"]) + "  ")
            if p.get("stack"):
                pdf.set_font("Times", "I", sz(9))
                pdf.set_text_color(*MUTED)
                pdf.write(sz(12), _clean(p["stack"]))
            pdf.ln(sz(12))
            pdf.set_x(pdf.l_margin)
            bullets(p.get("bullets", []))
            pdf.ln(sz(2))

    if d.get("education"):
        section("Education")
        role_block(d["education"])

    used = pdf.get_y()
    limit = pdf.h - pdf.b_margin
    if used > limit and scale > 0.8:
        # overflowed — re-render a touch smaller (deterministic one-page fit)
        return build(out_path=out, scale=scale - 0.04)
    pdf.output(out)
    logger.info(f"resume built: {out} (scale={scale:.2f}, y={used:.0f}/{limit:.0f})")
    return out
