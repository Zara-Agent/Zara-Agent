"""
job_agent.py — Sub-agent for job hunting:
  • Scrapes LinkedIn, Indeed, Naukri, Glassdoor for latest job postings
  • Filters by role, location, keywords
  • Generates a tailored resume (plain text + optional Markdown)
  • Generates a cover letter
  • Sends results to Telegram as formatted messages + file attachments

Registered as sub-agent "job_hunter".

Usage from Telegram:
  "find Python developer jobs in Mumbai"
  "search AI engineer remote jobs"
  "generate resume for data scientist role at Infosys"
  /agent job_hunter find software engineer jobs in Bangalore
"""
import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests

from core.config import DATA_DIR, MODEL, OLLAMA_URL
from agents.subagent_base import BaseSubAgent, SubAgentResult, register
from utils.web_utils import web_fetch, web_search

logger = logging.getLogger(__name__)


# ── Profile store ─────────────────────────────────────────────────────────────

_PROFILE_FILE = Path(DATA_DIR) / "job_profile.json"

DEFAULT_PROFILE = {
    "name":          "Owner",
    "title":         "Software Developer",
    "experience":    "3 years",
    "skills":        ["Python", "AI/ML", "Automation", "Telegram Bots", "FastAPI"],
    "education":     "B.Tech Computer Science",
    "location":      "Mumbai, India",
    "email":         "",
    "phone":         "",
    "linkedin":      "",
    "github":        "",
    "summary":       "Passionate developer specialising in AI automation, bots, and backend systems.",
    "target_roles":  ["Software Engineer", "Python Developer", "AI Engineer"],
    "target_locs":   ["Mumbai", "Remote", "Pune", "Bangalore"],
    "salary_range":  "8-15 LPA",
    "work_type":     "Remote/Hybrid preferred",
}


def load_profile() -> Dict:
    try:
        if _PROFILE_FILE.exists():
            return json.loads(_PROFILE_FILE.read_text())
    except Exception:
        pass
    _PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PROFILE_FILE.write_text(json.dumps(DEFAULT_PROFILE, indent=2))
    return DEFAULT_PROFILE.copy()


def save_profile(profile: Dict):
    _PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PROFILE_FILE.write_text(json.dumps(profile, indent=2))


# ── Job scraping ──────────────────────────────────────────────────────────────

def _scrape_indeed(role: str, location: str = "India", num: int = 10) -> List[Dict]:
    """Scrape Indeed via DuckDuckGo search (no official API needed)."""
    query   = f'site:indeed.com/viewjob "{role}" "{location}"'
    results = []
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0"
        }
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=15,
        )
        titles   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*>(.*?)</a>', r.text, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
        urls     = re.findall(r'class="result__url"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)

        for i in range(min(num, len(titles))):
            title   = re.sub(r'<[^>]+>', '', titles[i]).strip()
            snippet = re.sub(r'<[^>]+>', '', snippets[i] if i < len(snippets) else '').strip()
            url_str = re.sub(r'<[^>]+>', '', urls[i]    if i < len(urls)     else '').strip()
            # DuckDuckGo returns schemeless URLs - ensure https:// prefix
            if url_str and not url_str.startswith("http"):
                url_str = "https://" + url_str
            if title:
                results.append({
                    "title":   title,
                    "source":  "Indeed",
                    "snippet": snippet,
                    "url":     url_str,
                })
    except Exception as e:
        logger.warning(f"Indeed scrape error: {e}")
    return results


def _scrape_naukri(role: str, location: str = "India", num: int = 10) -> List[Dict]:
    query = f'site:naukri.com "{role}" {location} jobs'
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0"
        }
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=15,
        )
        titles   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*>(.*?)</a>', r.text, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
        urls     = re.findall(r'class="result__url"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)

        results = []
        for i in range(min(num, len(titles))):
            title   = re.sub(r'<[^>]+>', '', titles[i]).strip()
            snippet = re.sub(r'<[^>]+>', '', snippets[i] if i < len(snippets) else '').strip()
            url_str = re.sub(r'<[^>]+>', '', urls[i]    if i < len(urls)     else '').strip()
            # DuckDuckGo returns schemeless URLs - ensure https:// prefix
            if url_str and not url_str.startswith("http"):
                url_str = "https://" + url_str
            if title:
                results.append({
                    "title":   title,
                    "source":  "Naukri",
                    "snippet": snippet,
                    "url":     url_str,
                })
        return results
    except Exception as e:
        logger.warning(f"Naukri scrape error: {e}")
        return []


def _scrape_linkedin(role: str, location: str = "India", num: int = 10) -> List[Dict]:
    """
    LinkedIn doesn't allow direct scraping but DuckDuckGo shows LinkedIn results.
    """
    query = f'site:linkedin.com/jobs "{role}" {location}'
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0"
        }
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=15,
        )
        titles   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*>(.*?)</a>', r.text, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
        urls     = re.findall(r'class="result__url"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)

        results = []
        for i in range(min(num, len(titles))):
            title   = re.sub(r'<[^>]+>', '', titles[i]).strip()
            snippet = re.sub(r'<[^>]+>', '', snippets[i] if i < len(snippets) else '').strip()
            url_str = re.sub(r'<[^>]+>', '', urls[i]    if i < len(urls)     else '').strip()
            # DuckDuckGo returns schemeless URLs - ensure https:// prefix
            if url_str and not url_str.startswith("http"):
                url_str = "https://" + url_str
            if title and "linkedin" in url_str.lower():
                results.append({
                    "title":   title,
                    "source":  "LinkedIn",
                    "snippet": snippet,
                    "url":     url_str,
                })
        return results
    except Exception as e:
        logger.warning(f"LinkedIn scrape error: {e}")
        return []


def _scrape_glassdoor(role: str, location: str = "India", num: int = 5) -> List[Dict]:
    query = f'site:glassdoor.com/job-listing "{role}" {location}'
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=15,
        )
        titles   = re.findall(r'class="result__title"[^>]*>.*?<a[^>]*>(.*?)</a>', r.text, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)
        urls     = re.findall(r'class="result__url"[^>]*>(.*?)</(?:a|span)>', r.text, re.DOTALL)

        results = []
        for i in range(min(num, len(titles))):
            title   = re.sub(r'<[^>]+>', '', titles[i]).strip()
            snippet = re.sub(r'<[^>]+>', '', snippets[i] if i < len(snippets) else '').strip()
            url_str = re.sub(r'<[^>]+>', '', urls[i]    if i < len(urls)     else '').strip()
            # DuckDuckGo returns schemeless URLs - ensure https:// prefix
            if url_str and not url_str.startswith("http"):
                url_str = "https://" + url_str
            if title:
                results.append({
                    "title":   title,
                    "source":  "Glassdoor",
                    "snippet": snippet,
                    "url":     url_str,
                })
        return results
    except Exception as e:
        logger.warning(f"Glassdoor scrape error: {e}")
        return []


def search_all_portals(role: str, location: str = "India", num_each: int = 8) -> List[Dict]:
    """Aggregate results from all job portals."""
    all_jobs = []
    # 2026-11-06: the DuckDuckGo-HTML scrapers below return 0 (DDG blocks
    # them), so every search said "no jobs found". Lead with the key-less job
    # board APIs (Remotive/RemoteOK/Jobicy/Arbeitnow) that Zara's job_search uses.
    try:
        from utils.jobs import search_jobs as _board_search
        for j in _board_search(role, "" if location.lower() in ("india", "") else location,
                               limit=num_each * 2):
            company = j.get("company") or ""
            all_jobs.append({
                "title": f"{j.get('title','')}" + (f" — {company}" if company else ""),
                "source": j.get("source") or "job board",
                "snippet": " ".join((j.get("description") or "").split())[:240],
                "url": j.get("url") or "",
                "location": j.get("location") or "",
            })
    except Exception as e:
        logger.warning(f"job board search error: {e}")
    for fn in [_scrape_linkedin, _scrape_indeed, _scrape_naukri, _scrape_glassdoor]:
        try:
            all_jobs.extend(fn(role, location, num_each))
            time.sleep(0.5)  # be polite
        except Exception as e:
            logger.warning(f"Portal scrape error: {e}")
    return all_jobs


# ── Resume & cover letter generation ─────────────────────────────────────────

def _profile_to_text(profile: Dict) -> str:
    skills = ", ".join(profile.get("skills", []))
    return (
        f"Name: {profile.get('name', 'Owner')}\n"
        f"Target title: {profile.get('title', 'Software Developer')}\n"
        f"Experience: {profile.get('experience', '')}\n"
        f"Skills: {skills}\n"
        f"Education: {profile.get('education', '')}\n"
        f"Location: {profile.get('location', '')}\n"
        f"Summary: {profile.get('summary', '')}\n"
        f"Preferred work type: {profile.get('work_type', '')}\n"
        f"Target salary: {profile.get('salary_range', '')}\n"
    )


def generate_resume_markdown(
    profile: Dict,
    target_role: str = "",
    job_description: str = "",
    llm_fn=None,
) -> str:
    """Generate a Markdown resume tailored to the given role/JD."""
    profile_text = _profile_to_text(profile)
    target_hint  = f"Target role: {target_role}\n" if target_role else ""
    jd_hint      = f"\nJob Description Highlights:\n{job_description[:500]}\n" if job_description else ""

    prompt = (
        "You are an expert resume writer. Create a clean, ATS-friendly Markdown resume "
        "using ONLY the information provided. Do not invent experience or skills. "
        "Include: Header (name, contact), Professional Summary, Skills, Experience (if provided), "
        "Projects, Education. Use action verbs. Keep it to 1 page worth of content.\n\n"
        f"Candidate Profile:\n{profile_text}\n"
        f"{target_hint}{jd_hint}"
        "\nOutput ONLY the Markdown resume, no preamble."
    )
    if llm_fn:
        return llm_fn([{"role": "user", "content": prompt}], temperature=0.4)
    return ""


def generate_cover_letter(
    profile: Dict,
    company: str = "",
    role: str = "",
    job_snippet: str = "",
    llm_fn=None,
) -> str:
    profile_text = _profile_to_text(profile)
    prompt = (
        "Write a concise, compelling cover letter (3 short paragraphs). "
        "Opening: why this role + company excites me. "
        "Middle: 2-3 specific skills/experiences that match. "
        "Closing: call to action. Professional but warm tone.\n\n"
        f"Candidate: {profile_text}\n"
        f"Applying for: {role} at {company or 'this company'}\n"
        f"Job info: {job_snippet[:400]}\n\n"
        "Output only the letter, no extra commentary."
    )
    if llm_fn:
        return llm_fn([{"role": "user", "content": prompt}], temperature=0.7)
    return ""


# ── Sub-agent class ───────────────────────────────────────────────────────────

class JobHunterAgent(BaseSubAgent):
    name        = "job_hunter"
    description = (
        "Search LinkedIn, Indeed, Naukri, Glassdoor for jobs. "
        "Generate tailored resumes and cover letters."
    )
    system_prompt = (
        "You are an expert job search assistant for Owner. "
        "You search multiple job portals, filter relevant results, "
        "and generate high-quality tailored resumes and cover letters."
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        ctx     = context or {}
        profile = load_profile()

        # ── extract intent via LLM ────────────────────────────────────────────
        intent_prompt = [
            {
                "role": "system",
                "content": (
                    "Extract job search intent from the task. "
                    "Return JSON only, keys: role (str), location (str), action (str: search|resume|cover_letter|all), "
                    "company (str), job_description (str). "
                    "Defaults: location=India, action=search."
                ),
            },
            {"role": "user", "content": task},
        ]
        raw_intent = await self._llm_async(intent_prompt, temperature=0.1)
        try:
            # strip possible markdown fences
            raw_intent = re.sub(r"```json|```", "", raw_intent).strip()
            intent     = json.loads(raw_intent)
        except Exception:
            intent = {"role": task, "location": "India", "action": "search", "company": "", "job_description": ""}

        role     = intent.get("role", task)
        location = intent.get("location", ctx.get("location", "India"))
        action   = intent.get("action", "search")
        company  = intent.get("company", "")
        jd       = intent.get("job_description", "")

        output_parts: List[str] = []
        files_sent:   List[str] = []

        # ── search portals ────────────────────────────────────────────────────
        if action in ("search", "all"):
            if chat_id:
                await self.send_to_telegram(chat_id, f"🔍 Searching for **{role}** jobs in **{location}**...")

            loop    = asyncio.get_event_loop()
            jobs    = await loop.run_in_executor(
                None, search_all_portals, role, location, 8
            )

            if not jobs:
                output_parts.append("😔 No jobs found on any portal. Try a broader search term.")
            else:
                # AI-filter: pick top 10 most relevant
                job_list_text = "\n".join(
                    f"{i+1}. [{j['source']}] {j['title']} — {j['snippet'][:100]}"
                    for i, j in enumerate(jobs[:30])
                )
                filter_prompt = [
                    {
                        "role": "system",
                        "content": (
                            f"Pick the top 10 most relevant job listings for a {role} role. "
                            "Return a JSON list of the numbers (1-based). Return ONLY the JSON list."
                        ),
                    },
                    {"role": "user", "content": job_list_text},
                ]
                raw_picks = await self._llm_async(filter_prompt, temperature=0.1)
                try:
                    raw_picks = re.sub(r"```json|```", "", raw_picks).strip()
                    picks     = json.loads(raw_picks)
                    top_jobs  = [jobs[i - 1] for i in picks if 0 < i <= len(jobs)]
                except Exception:
                    top_jobs = jobs[:10]

                lines = [f"💼 **{role} jobs in {location}** — {len(top_jobs)} results\n"]
                for j in top_jobs:
                    source_icon = {"LinkedIn": "🔵", "Indeed": "🟣", "Naukri": "🟠", "Glassdoor": "🟢"}.get(j["source"], "⚪")
                    lines.append(
                        f"{source_icon} **{j['title']}** [{j['source']}]\n"
                        f"   {j['snippet'][:120]}\n"
                        f"   🔗 {j['url']}\n"
                    )
                output_parts.append("\n".join(lines))

                # Save to file
                ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
                jobs_file = Path(DATA_DIR) / f"jobs_{role.replace(' ','_')}_{ts}.json"
                jobs_file.parent.mkdir(parents=True, exist_ok=True)
                jobs_file.write_text(json.dumps(top_jobs, indent=2))
                files_sent.append(str(jobs_file))

        # ── generate resume ───────────────────────────────────────────────────
        if action in ("resume", "all"):
            if chat_id:
                await self.send_to_telegram(chat_id, f"📝 Generating tailored resume for **{role}**...")

            resume_md = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: generate_resume_markdown(profile, role, jd, self._llm)
            )

            if resume_md:
                ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
                resume_path = Path(DATA_DIR) / f"resume_{role.replace(' ','_')}_{ts}.md"
                resume_path.parent.mkdir(parents=True, exist_ok=True)
                resume_path.write_text(resume_md, encoding="utf-8")

                if chat_id:
                    await self.send_file_to_telegram(
                        chat_id, str(resume_path),
                        f"📄 Your tailored resume for {role}"
                    )
                files_sent.append(str(resume_path))
                output_parts.append(f"✅ Resume generated and sent: `{resume_path.name}`")
            else:
                output_parts.append("❌ Resume generation failed. Update your profile with /jobprofile")

        # ── generate cover letter ─────────────────────────────────────────────
        if action == "cover_letter":
            if chat_id:
                await self.send_to_telegram(
                    chat_id, f"✉️ Writing cover letter for **{role}** at **{company or 'the company'}**..."
                )

            cover = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: generate_cover_letter(profile, company, role, jd, self._llm)
            )

            if cover:
                ts         = datetime.now().strftime("%Y%m%d_%H%M%S")
                cover_path = Path(DATA_DIR) / f"cover_{role.replace(' ','_')}_{ts}.txt"
                cover_path.write_text(cover, encoding="utf-8")
                if chat_id:
                    await self.send_file_to_telegram(
                        chat_id, str(cover_path),
                        f"✉️ Cover letter for {role}{f' at {company}' if company else ''}"
                    )
                files_sent.append(str(cover_path))
                output_parts.append(f"✅ Cover letter ready: `{cover_path.name}`")

        final_output = "\n\n".join(output_parts) if output_parts else "✅ Done"
        return SubAgentResult(output=final_output, files=files_sent)


# Register
_job_agent = JobHunterAgent()
register(_job_agent)
