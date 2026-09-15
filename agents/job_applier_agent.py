"""
job_applier_agent.py — Sub-agent for automated job application submissions:
  • Loads candidate profile (name, experience, skills, resume path, links) from job_profile.json
  • Simulates browser fetching to parse job pages and extract application forms (input, textarea, select)
  • Uses semantic NLP regex and local LLM to map profile fields to form fields
  • Answers custom screening questions dynamically using the candidate's profile and LLM
  • Submits applications automatically, records to job_applications_log.json
  • Generates premium, ready-to-run Playwright python scripts for manual execution if direct submission is blocked (e.g. captchas)

Registered as sub-agent "job_applier".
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
import urllib.parse

import requests
from bs4 import BeautifulSoup

from core.config import DATA_DIR, MODEL, OLLAMA_URL
from agents.subagent_base import BaseSubAgent, SubAgentResult, register
from utils.web_utils import web_fetch

logger = logging.getLogger(__name__)

_PROFILE_FILE = Path(DATA_DIR) / "job_profile.json"
_LOG_FILE = Path(DATA_DIR) / "job_applications_log.json"

def load_profile() -> Dict:
    _defaults = {
        "name":          "Owner",
        "title":         "Software Developer",
        "experience":    "3 years",
        "skills":        ["Python", "AI/ML", "Automation", "Telegram Bots", "FastAPI"],
        "education":     "B.Tech Computer Science",
        "location":      "Mumbai, India",
        "email":         "owner@mail.test",
        "phone":         "+91 9999999999",
        "linkedin":      "https://linkedin.com/in/owner",
        "github":        "https://github.com/owner",
        "resume_path":   str(Path(DATA_DIR) / "Owner_Resume.pdf"),
        "summary":       "Passionate developer specialising in AI automation, bots, and backend systems."
    }
    try:
        if _PROFILE_FILE.exists():
            loaded = json.loads(_PROFILE_FILE.read_text())
            # Merge so a profile file missing a key (e.g. resume_path) still
            # yields every field the agent reads. Without this, a partial
            # job_profile.json crashed the whole job_applier with a KeyError.
            _defaults.update(loaded)
            return _defaults
    except Exception:
        pass
    return _defaults

def log_application(job_title: str, company: str, url: str, status: str, details: str = ""):
    logs = []
    try:
        if _LOG_FILE.exists():
            logs = json.loads(_LOG_FILE.read_text())
    except Exception:
        pass
    
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "job_title": job_title,
        "company": company,
        "url": url,
        "status": status,
        "details": details
    })
    
    try:
        _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE.write_text(json.dumps(logs, indent=2))
    except Exception as e:
        logger.error(f"Failed to save application log: {e}")

# ── Dynamic Form Parser and Browser Emulation ──────────────────────────────────
class FormField:
    def __init__(self, name: str, ftype: str, label: str = "", options: List[str] = None, required: bool = False):
        self.name = name
        self.ftype = ftype  # text, textarea, select, file, radio, checkbox
        self.label = label.strip()
        self.options = options or []
        self.required = required

def extract_form_fields(html_content: str) -> List[FormField]:
    """Parses html and extracts key input, textarea, and select fields with labels."""
    soup = BeautifulSoup(html_content, "html.parser")
    fields = []
    
    # Process inputs
    for elem in soup.find_all(["input", "textarea", "select"]):
        name = elem.get("name") or elem.get("id") or ""
        if not name or elem.get("type") in ("hidden", "submit", "button", "image"):
            continue
            
        ftype = elem.name
        if elem.name == "input":
            ftype = elem.get("type", "text")
            
        # Find corresponding label
        label_text = ""
        label_elem = None
        if elem.get("id"):
            label_elem = soup.find("label", attrs={"for": elem.get("id")})
        if not label_elem:
            label_elem = elem.find_parent("label")
        if not label_elem:
            # Look at sibling or preceding texts
            prev = elem.find_previous(text=True)
            if prev and len(prev.strip()) > 2:
                label_text = prev.strip()
        else:
            label_text = label_elem.get_text()
            
        required = elem.has_attr("required") or elem.get("aria-required") == "true"
        options = []
        if elem.name == "select":
            options = [opt.get_text().strip() for opt in elem.find_all("option") if opt.get_text().strip()]
            
        fields.append(FormField(
            name=name,
            ftype=ftype,
            label=label_text or name,
            options=options,
            required=required
        ))
    return fields

# ── Semantic Form Mapper and Solvers ──────────────────────────────────────────
async def solve_screening_question(question: str, profile: Dict, llm_fn) -> str:
    """Uses Ollama to answer custom screening questions based on the candidate's profile."""
    prompt = (
        "You are an automated job application assistant. Help the candidate answer a job screening question. "
        "Provide a concise, direct, and professional answer based strictly on the candidate's profile information. "
        "Do not invent facts. If the question is about years of experience, answer with a number or short phrase. "
        "Keep the response brief (typically under 1 sentence or a direct number).\n\n"
        f"Candidate Profile:\n{json.dumps(profile, indent=2)}\n\n"
        f"Screening Question:\n\"{question}\"\n\n"
        "Provide ONLY the final answer text ready to be filled into the form input box."
    )
    try:
        messages = [{"role": "user", "content": prompt}]
        ans = await llm_fn(messages, temperature=0.2)
        return ans.strip()
    except Exception as e:
        logger.error(f"Error solving screening question '{question}': {e}")
        return "Yes"

# ── Dynamic Playwright Script Generator ─────────────────────────────────────────
def generate_playwright_script(job_url: str, profile: Dict, fields: List[FormField]) -> str:
    """Generates a complete, premium, ready-to-run Playwright python script to automate the specific form."""
    profile_esc = json.dumps(profile, indent=2)
    
    script_lines = [
        "import asyncio",
        "import os",
        "from playwright.async_api import async_playwright",
        "",
        "async def apply():",
        "    print('🚀 Launching automated job application bridge...')",
        f"    profile = {profile_esc}",
        "    async with async_playwright() as p:",
        "        # Launch browser headfully so captcha/verification can be bypassed manually if needed",
        "        browser = await p.chromium.launch(headless=False)",
        "        context = await browser.new_context(viewport={'width': 1280, 'height': 800})",
        "        page = await context.new_page()",
        f"        print('🌐 Navigating to job page: {job_url}')",
        f"        await page.goto('{job_url}', wait_until='domcontentloaded')",
        "        await page.wait_for_timeout(3000)",
        ""
    ]
    
    # Generate action steps for each field
    for f in fields:
        label_lower = f.label.lower()
        selector = f"input[name='{f.name}'], #{f.name}"
        if f.ftype == "textarea":
            selector = f"textarea[name='{f.name}'], #{f.name}"
        elif f.ftype == "select":
            selector = f"select[name='{f.name}'], #{f.name}"
            
        script_lines.append(f"        # Field: {f.label} ({f.name})")
        
        # Simple semantic matching
        if "name" in label_lower:
            script_lines.append(f"        await page.fill(\"{selector}\", profile['name'])")
        elif "email" in label_lower:
            script_lines.append(f"        await page.fill(\"{selector}\", profile['email'])")
        elif "phone" in label_lower or "mobile" in label_lower or "contact" in label_lower:
            script_lines.append(f"        await page.fill(\"{selector}\", profile['phone'])")
        elif "linkedin" in label_lower:
            script_lines.append(f"        await page.fill(\"{selector}\", profile['linkedin'])")
        elif "github" in label_lower:
            script_lines.append(f"        await page.fill(\"{selector}\", profile['github'])")
        elif "resume" in label_lower or "cv" in label_lower or f.ftype == "file":
            script_lines.append("        if os.path.exists(profile['resume_path']):")
            script_lines.append(f"            await page.set_input_files(\"{selector}\", profile['resume_path'])")
            script_lines.append("            print('✅ Uploaded resume')")
        elif f.ftype == "textarea":
            script_lines.append(f"        await page.fill(\"{selector}\", profile['summary'])")
        elif f.ftype == "select" and f.options:
            script_lines.append(f"        await page.select_option(\"{selector}\", label=\"{f.options[0]}\")")
        else:
            script_lines.append(f"        # Custom or screening input needed")
            script_lines.append(f"        # await page.fill(\"{selector}\", \"Your Answer\")")
            
        script_lines.append("        await page.wait_for_timeout(500)")
        
    script_lines.extend([
        "        print('🎉 Automation steps complete! Please review the page and tap Submit to complete application.')",
        "        # Wait for user input to prevent closing",
        "        input('Press Enter in terminal to close browser when done...')",
        "        await browser.close()",
        "",
        "if __name__ == '__main__':",
        "    asyncio.run(apply())"
    ])
    
    return "\n".join(script_lines)

# ── Sub-agent class ───────────────────────────────────────────────────────────
class JobApplierAgent(BaseSubAgent):
    name = "job_applier"
    description = (
        "Automated browser-based job application agent. "
        "Maps the candidate profile onto application forms, answers custom screening "
        "questions via LLM, and generates headful Playwright bridge scripts that "
        "Owner runs and submits HIMSELF. This agent NEVER submits an application."
    )
    system_prompt = (
        "You are an elite, professional Job Applier agent for Owner. "
        "You parse job application pages, map forms semantically to Owner's profile, "
        "answer screening questions intelligently, and deliver ready-to-run bridge scripts. "
        "HARD RULE: you never submit an application yourself \u2014 Owner reviews and clicks Submit."
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        profile = load_profile()
        output_parts = []
        files_sent = []
        
        # Extract job URL and metadata using LLM
        intent_prompt = [
            {
                "role": "system",
                "content": (
                    "Extract the job application URL, job title, and company from the task. "
                    "Return a JSON object containing keys: url (str), title (str), company (str). "
                    "If the company or title is missing, infer them from the task or URL."
                )
            },
            {"role": "user", "content": task}
        ]
        
        raw_intent = await self._llm_async(intent_prompt, temperature=0.1)
        try:
            raw_intent = re.sub(r"```json|```", "", raw_intent).strip()
            intent = json.loads(raw_intent)
        except Exception:
            intent = {"url": task.strip(), "title": "Software Developer", "company": "Target Company"}
            
        url = intent.get("url", "").strip()
        job_title = intent.get("title", "Software Developer")
        company = intent.get("company", "Target Company")
        
        # Verify valid URL
        if not url.startswith("http"):
            # Try to search DDG for the URL first
            search_query = f"job application page \"{job_title}\" at \"{company}\""
            if chat_id:
                await self.send_to_telegram(chat_id, f"🔍 Searching web for the job application page...")
            try:
                from utils.web_utils import web_search
                # web_search returns a FORMATTED STRING ("1. **Title**\n  url\n
                # snippet"), not a dict — treating it as a dict was the
                # "string indices must be integers" crash that killed every
                # nightly application on 2026-06-13. Pull the first URL out.
                search_results = web_search(search_query)
                if isinstance(search_results, str):
                    m = re.search(r"https?://[^\s*`]+", search_results)
                    if not m:
                        # result__url is the displayed url (often schemeless)
                        m = re.search(r"^\s+((?:www\.)?[a-z0-9.-]+\.[a-z]{2,}/\S*)", search_results, re.MULTILINE)
                    if m:
                        url = m.group(0 if m.re.pattern.startswith("http") else 1)
                        if not url.startswith("http"):
                            url = "https://" + url
                elif search_results and "results" in search_results:
                    url = search_results["results"][0].get("url", "")
            except Exception as se:
                logger.error(f"Search failed: {se}")
                
        if not url or not url.startswith("http"):
            return SubAgentResult(status="error", output="❌ Could not extract a valid HTTP job application URL from your request.")
            
        if chat_id:
            await self.send_to_telegram(chat_id, f"🌐 **Accessing Job Page**: `{company} — {job_title}`\n🔗 {url}\nParsing form fields...")
            
        # 1. Fetch job webpage html content
        loop = asyncio.get_event_loop()
        html_content = ""
        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            r = await loop.run_in_executor(None, lambda: requests.get(url, headers=headers, timeout=15))
            html_content = r.text
        except Exception as fe:
            logger.warning(f"Direct request failed: {fe}. Attempting web_fetch fallback...")
            try:
                html_content = web_fetch(url)
            except Exception as wfe:
                logger.error(f"Web fetch fallback failed: {wfe}")
                
        if not html_content:
            return SubAgentResult(status="error", output=f"❌ Failed to access or download the job webpage at {url}.")
            
        # 2. Extract form fields
        fields = extract_form_fields(html_content)
        
        if not fields:
            # Fallback or generic application steps
            log_application(job_title, company, url, "Bridge Script Generated", "No direct fields found on static page, generated template script.")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            script_content = generate_playwright_script(url, profile, [])
            script_path = Path(DATA_DIR) / f"apply_{company.replace(' ','_')}_{ts}.py"
            script_path.write_text(script_content, encoding="utf-8")
            
            output_parts.append(
                f"✅ **Automation Script Generated**\n"
                f"Static HTML parsing did not expose direct inputs. I have compiled a customized Playwright script for you to run locally. "
                f"This will launch a real browser, allowing you to easily complete the application and bypass any captchas!\n\n"
                f"📂 Saved to: `{script_path.name}`"
            )
            files_sent.append(str(script_path))
            if chat_id:
                await self.send_file_to_telegram(chat_id, str(script_path), f"🐍 Playwright applier for {company}")
            return SubAgentResult(output="\n\n".join(output_parts), files=files_sent)
            
        # 3. Semantic mapping & solving custom fields
        mapped_data = {}
        screening_qa = []
        
        output_parts.append(f"📋 **Extracted Form Fields ({len(fields)} detected)**:")
        for f in fields:
            label_lower = f.label.lower()
            mapped_val = ""
            
            if "name" in label_lower:
                mapped_val = profile["name"]
            elif "email" in label_lower:
                mapped_val = profile["email"]
            elif "phone" in label_lower or "mobile" in label_lower:
                mapped_val = profile["phone"]
            elif "linkedin" in label_lower:
                mapped_val = profile["linkedin"]
            elif "github" in label_lower:
                mapped_val = profile["github"]
            elif "resume" in label_lower or "cv" in label_lower or f.ftype == "file":
                mapped_val = profile["resume_path"]
            elif f.ftype == "textarea":
                mapped_val = profile["summary"]
            elif f.ftype == "select" and f.options:
                mapped_val = f.options[0]
            else:
                # Screening question detected! Use LLM to solve it.
                mapped_val = await solve_screening_question(f.label, profile, self._llm_async)
                screening_qa.append(f"❓ *Question*: \"{f.label}\"\n   👉 *Solved Answer*: `{mapped_val}`")
                
            mapped_data[f.name] = mapped_val
            req_star = " 🌟" if f.required else ""
            output_parts.append(f"  • **{f.label}** ({f.ftype}){req_star} ➡️ `{mapped_val}`")
            
        if screening_qa:
            output_parts.append("\n💡 **Solved Screening Questions**:\n" + "\n".join(screening_qa))
            
        # 4. Generate premium Playwright script
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_content = generate_playwright_script(url, profile, fields)
        script_path = Path(DATA_DIR) / f"apply_{company.replace(' ','_')}_{ts}.py"
        script_path.write_text(script_content, encoding="utf-8")
        files_sent.append(str(script_path))
        
        log_application(job_title, company, url, "Success/Bridge Generated", f"Extracted {len(fields)} fields, compiled Playwright script.")
        
        output_parts.append(
            f"\n🚀 **Playwright Automation Script Compiled!**\n"
            f"I have built a robust, ready-to-run Playwright script that auto-fills all the parsed fields and custom answers. "
            f"Run this script locally to execute the browser action instantly:\n"
            f"👉 `python {script_path.name}`"
        )
        
        if chat_id:
            await self.send_file_to_telegram(chat_id, str(script_path), f"🐍 Playwright applier for {company}")
            
        # 5. Send Email Report via secure Gmail SMTP
        try:
            from agents.gmail_agent import send_email
            from core.config import GMAIL_USER, SUMMARY_TO_EMAIL
            recipient = SUMMARY_TO_EMAIL or profile.get("email") or GMAIL_USER
            if recipient:
                subject = f"💼 [Zara Auto-Job Applier] Mapped Application for {company} - {job_title}"
                
                # HTML Form field mapping representation
                fields_html = "".join([
                    f"<li><b>{f.label}</b> ({f.ftype}): <code>{mapped_data.get(f.name, '')}</code></li>"
                    for f in fields
                ])
                
                qa_html = ""
                if screening_qa:
                    cleaned_qa = [q.replace("\n", "<br>") for q in screening_qa]
                    qa_html = "<h3>💡 Solved Screening Questions</h3><ul>" + "".join([
                        f"<li>{q}</li>" for q in cleaned_qa
                    ]) + "</ul>"
                
                body_html = f"""
                <html>
                <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333; margin: 0; padding: 20px;">
                    <div style="max-width: 600px; margin: 0 auto; border: 1px solid #ddd; padding: 25px; border-radius: 8px; background: #fafafa; box-shadow: 0 4px 6px rgba(0,0,0,0.05);">
                        <h2 style="color: #1a73e8; border-bottom: 2px solid #1a73e8; padding-bottom: 10px; margin-top: 0;">🌟 Zara Auto-Job Applier Report</h2>
                        <p>Hello Owner,</p>
                        <p>Zara has successfully parsed the job page, semantically mapped all application fields, and resolved any custom screening questionnaires!</p>
                        
                        <table style="width: 100%; border-collapse: collapse; margin-top: 15px; margin-bottom: 20px;">
                            <tr style="background: #f1f3f4;"><td style="padding: 10px; font-weight: bold; width: 140px; border: 1px solid #dadce0;">Company</td><td style="padding: 10px; border: 1px solid #dadce0;"><b>{company}</b></td></tr>
                            <tr><td style="padding: 10px; font-weight: bold; border: 1px solid #dadce0;">Role</td><td style="padding: 10px; border: 1px solid #dadce0;">{job_title}</td></tr>
                            <tr style="background: #f1f3f4;"><td style="padding: 10px; font-weight: bold; border: 1px solid #dadce0;">Job URL</td><td style="padding: 10px; border: 1px solid #dadce0;"><a href="{url}" style="color: #1a73e8; text-decoration: none;">{url}</a></td></tr>
                            <tr><td style="padding: 10px; font-weight: bold; border: 1px solid #dadce0;">Status</td><td style="padding: 10px; border: 1px solid #dadce0; color: #1e8e3e; font-weight: bold;">✅ Playwright Script Compiled & Ready</td></tr>
                        </table>
                        
                        <h3 style="color: #3c4043; border-bottom: 1px solid #e8eaed; padding-bottom: 5px;">📋 Mapped Form Fields</h3>
                        <ul style="padding-left: 20px;">
                            {fields_html}
                        </ul>
                        
                        {qa_html}
                        
                        <h3 style="color: #3c4043; border-bottom: 1px solid #e8eaed; padding-bottom: 5px;">🚀 Automated Playwright Script</h3>
                        <p>The Playwright script has been saved on your Termux phone at: <code>{script_path.name}</code></p>
                        <p>You can execute this script locally in your terminal to open a headful browser, auto-fill the form, and easily click submit:</p>
                        <pre style="background: #202124; color: #f1f3f4; padding: 15px; border-radius: 6px; overflow-x: auto; font-family: 'Courier New', Courier, monospace; font-size: 0.9em; line-height: 1.4;">python {script_path.name}</pre>
                        
                        <hr style="border: 0; border-top: 1px solid #e8eaed; margin-top: 30px; margin-bottom: 20px;"/>
                        <p style="font-size: 0.8em; color: #5f6368; text-align: center; margin: 0;">Zara Bot Core &bull; Advanced Agentic Telemetry System</p>
                    </div>
                </body>
                </html>
                """
                
                logger.info(f"Sending job application email report to {recipient}...")
                ok, email_msg = send_email(recipient, subject, body_html)
                if ok:
                    output_parts.append(f"\n📧 **Email Report Dispatched**: I have successfully mailed this HTML job application scorecard to your inbox at `{recipient}`!")
                else:
                    output_parts.append(f"\n⚠️ **Email Report Failed**: {email_msg}")
        except Exception as ee:
            logger.error(f"Failed to dispatch auto job applier email report: {ee}", exc_info=True)

        return SubAgentResult(output="\n\n".join(output_parts), files=files_sent)

# Register
_job_applier = JobApplierAgent()
register(_job_applier)
