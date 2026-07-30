"""
gmail_agent.py — Sub-agent that reads Gmail via IMAP and summarises emails.

Features:
  • Fetch unread emails (or N most recent)
  • Smart AI summary: groups by sender/topic, highlights urgent items
  • Search emails by keyword/sender
  • Mark as read
  • Draft reply suggestions
  • Daily digest: scheduled summary sent to Telegram

Registered as sub-agent "gmail".

Config needed in .env / environment:
  GMAIL_EMAIL         — your Gmail address
  GMAIL_APP_PASSWORD  — Gmail app-specific password (not your regular password)
                        Enable at https://myaccount.google.com/apppasswords

Usage from Telegram:
  "check my gmail"
  "any important emails?"
  "search emails from naukri"
  "summarise last 20 emails"
"""
import asyncio
import email
import email.header
import imaplib
import json
import logging
import re
import textwrap
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.config import DATA_DIR, GMAIL_PASSWORD, GMAIL_USER, MODEL, OLLAMA_URL
from agents.subagent_base import BaseSubAgent, SubAgentResult, register

logger = logging.getLogger(__name__)

# ── IMAP helpers ──────────────────────────────────────────────────────────────

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993


def _decode_header(raw) -> str:
    """Decode an email header (handles encoded-word syntax)."""
    parts = []
    for part, enc in email.header.decode_header(raw or ""):
        if isinstance(part, bytes):
            try:
                parts.append(part.decode(enc or "utf-8", errors="replace"))
            except Exception:
                parts.append(part.decode("utf-8", errors="replace"))
        else:
            parts.append(str(part))
    return " ".join(parts).strip()


def _get_body(msg: email.message.Message) -> str:
    """Extract plain-text body from email."""
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            ct  = part.get_content_type()
            cd  = str(part.get("Content-Disposition") or "")
            if ct == "text/plain" and "attachment" not in cd:
                try:
                    payload = part.get_payload(decode=True)
                    charset = part.get_content_charset() or "utf-8"
                    body    = payload.decode(charset, errors="replace")
                    break
                except Exception:
                    pass
    else:
        try:
            payload = msg.get_payload(decode=True)
            charset = msg.get_content_charset() or "utf-8"
            body    = payload.decode(charset, errors="replace") if payload else ""
        except Exception:
            body = ""

    # Strip HTML tags if HTML slipped through
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    return body[:2000]  # cap for LLM context


def _connect_imap() -> Optional[imaplib.IMAP4_SSL]:
    if not GMAIL_USER or not GMAIL_PASSWORD:
        logger.error("Gmail credentials not set (GMAIL_EMAIL / GMAIL_APP_PASSWORD)")
        return None
    try:
        imap = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
        imap.login(GMAIL_USER, GMAIL_PASSWORD)
        return imap
    except Exception as e:
        logger.error(f"IMAP connect error: {e}")
        return None


def fetch_emails(
    folder: str = "INBOX",
    limit: int = 20,
    unread_only: bool = False,
    search_query: str = "",
    from_sender: str = "",
    since_days: int = 7,
) -> Tuple[List[Dict], str]:
    """
    Fetch emails. Returns (list_of_emails, error_string).
    Each email dict: {id, subject, from, date, body, unread}.
    """
    imap = _connect_imap()
    if not imap:
        return [], "❌ Could not connect to Gmail. Check GMAIL_EMAIL and GMAIL_APP_PASSWORD."

    emails = []
    try:
        imap.select(folder)

        # Build search criteria
        criteria_parts = []
        if unread_only:
            criteria_parts.append("UNSEEN")
        if from_sender:
            criteria_parts.append(f'FROM "{from_sender}"')
        if search_query:
            criteria_parts.append(f'TEXT "{search_query}"')
        since = (datetime.now() - timedelta(days=since_days)).strftime("%d-%b-%Y")
        criteria_parts.append(f'SINCE {since}')

        criteria = " ".join(criteria_parts) if criteria_parts else "ALL"

        _, data = imap.search(None, criteria)
        ids = data[0].split() if data and data[0] else []
        ids = ids[-limit:]  # most recent

        for msg_id in reversed(ids):
            try:
                _, msg_data = imap.fetch(msg_id, "(RFC822 FLAGS)")
                if not msg_data or not msg_data[0]:
                    continue

                raw      = msg_data[0][1] if isinstance(msg_data[0], tuple) else None
                flags    = msg_data[0][0].decode() if isinstance(msg_data[0], tuple) and isinstance(msg_data[0][0], bytes) else ""
                unread   = "\\Seen" not in flags

                if not raw:
                    continue

                msg     = email.message_from_bytes(raw)
                subject = _decode_header(msg.get("Subject", "(no subject)"))
                sender  = _decode_header(msg.get("From", ""))
                date    = msg.get("Date", "")
                body    = _get_body(msg)

                emails.append({
                    "id":      msg_id.decode(),
                    "subject": subject,
                    "from":    sender,
                    "date":    date,
                    "body":    body,
                    "unread":  unread,
                })
            except Exception as e:
                logger.warning(f"Email parse error (id {msg_id}): {e}")
                continue

    except Exception as e:
        return [], f"❌ IMAP error: {e}"
    finally:
        try:
            imap.logout()
        except Exception:
            pass

    return emails, ""


def mark_as_read(email_ids: List[str]) -> bool:
    imap = _connect_imap()
    if not imap:
        return False
    try:
        imap.select("INBOX")
        for eid in email_ids:
            imap.store(eid.encode(), "+FLAGS", "\\Seen")
        imap.logout()
        return True
    except Exception as e:
        logger.error(f"Mark-as-read error: {e}")
        return False


# ── Sub-agent class ───────────────────────────────────────────────────────────

class GmailAgent(BaseSubAgent):
    name        = "gmail"
    description = (
        "Read, search, and summarise Gmail. "
        "Get unread count, smart digests, search by sender/keyword, draft replies."
    )
    system_prompt = (
        "You are Owner's personal email assistant. "
        "You read Gmail and provide concise, smart summaries. "
        "Highlight: urgent items, job-related emails, bills/payments, "
        "important notifications. Group similar emails together. "
        "Skip newsletters and spam unless asked."
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        ctx = context or {}

        if not GMAIL_USER or not GMAIL_PASSWORD:
            return SubAgentResult(
                status="error",
                output=(
                    "❌ Gmail not configured.\n\n"
                    "Set these environment variables:\n"
                    "`GMAIL_EMAIL` — your Gmail address\n"
                    "`GMAIL_APP_PASSWORD` — Gmail app password\n\n"
                    "Get app password at: https://myaccount.google.com/apppasswords"
                ),
            )

        task_lower = task.lower()

        # ── intent parsing ────────────────────────────────────────────────────
        intent_prompt = [
            {
                "role": "system",
                "content": (
                    "Parse the email task. Return JSON only, keys:\n"
                    "action (string: unread|search|summary|count|digest),\n"
                    "search_query (string),\n"
                    "from_sender (string),\n"
                    "limit (int, default 20),\n"
                    "unread_only (bool),\n"
                    "since_days (int, default 7).\n"
                    "Return ONLY valid JSON, no other text."
                ),
            },
            {"role": "user", "content": task},
        ]

        raw = await self._llm_async(intent_prompt, temperature=0.1)
        try:
            raw    = re.sub(r"```json|```", "", raw).strip()
            intent = json.loads(raw)
        except Exception:
            # Fallback defaults
            intent = {
                "action":       "summary",
                "search_query": "",
                "from_sender":  "",
                "limit":        20,
                "unread_only":  False,
                "since_days":   7,
            }

        action       = intent.get("action", "summary")
        search_query = intent.get("search_query", "")
        from_sender  = intent.get("from_sender", "")
        limit        = min(int(intent.get("limit", 20)), 50)
        unread_only  = bool(intent.get("unread_only", action == "unread"))
        since_days   = int(intent.get("since_days", 7))

        if chat_id:
            await self.send_to_telegram(chat_id, "📬 Checking Gmail...")

        # ── fetch emails ──────────────────────────────────────────────────────
        loop = asyncio.get_event_loop()
        emails, err = await loop.run_in_executor(
            None,
            lambda: fetch_emails(
                folder="INBOX",
                limit=limit,
                unread_only=unread_only,
                search_query=search_query,
                from_sender=from_sender,
                since_days=since_days,
            ),
        )

        if err:
            return SubAgentResult(status="error", output=err)

        if not emails:
            qualifier = "unread " if unread_only else ""
            qualifier += f"matching '{search_query}' " if search_query else ""
            return SubAgentResult(
                output=f"📭 No {qualifier}emails in the last {since_days} days."
            )

        # ── count only ────────────────────────────────────────────────────────
        if action == "count":
            unread_count = sum(1 for e in emails if e["unread"])
            return SubAgentResult(
                output=(
                    f"📬 **Gmail Inbox** (last {since_days} days)\n"
                    f"Total: {len(emails)} | Unread: {unread_count}"
                )
            )

        # ── build email list for LLM ──────────────────────────────────────────
        email_text = ""
        for i, em in enumerate(emails[:30]):
            unread_mark = "🔴 " if em["unread"] else "   "
            email_text += (
                f"{i+1}. {unread_mark}From: {em['from'][:50]}\n"
                f"   Subject: {em['subject'][:80]}\n"
                f"   Date: {em['date'][:30]}\n"
                f"   Preview: {em['body'][:200]}\n\n"
            )

        # ── AI summary ────────────────────────────────────────────────────────
        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "You are Owner's email assistant. Summarise the emails below.\n"
                    "Format:\n"
                    "📬 **Gmail Summary** (N emails, N unread)\n\n"
                    "🔴 **Urgent/Important:**\n- list urgent items\n\n"
                    "💼 **Job/Work related:**\n- list these\n\n"
                    "💰 **Bills/Payments:**\n- list these\n\n"
                    "📋 **Other notable:**\n- everything else worth mentioning\n\n"
                    "🗑️ **Skipped:** X newsletters/promotions\n\n"
                    "Keep each bullet to 1-2 lines. Include sender name."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Summarise these {len(emails)} emails "
                    f"({sum(1 for e in emails if e['unread'])} unread):\n\n"
                    f"{email_text}"
                ),
            },
        ]

        summary = await self._llm_async(summary_prompt, temperature=0.4, ctx=16384)

        if not summary:
            # Fallback: manual formatting
            lines = [
                f"📬 **Gmail** — {len(emails)} emails "
                f"({sum(1 for e in emails if e['unread'])} unread)\n"
            ]
            for em in emails[:15]:
                unread_mark = "🔴 " if em["unread"] else "   "
                sender_short = em["from"].split("<")[0].strip()[:30]
                lines.append(f"{unread_mark}**{sender_short}**: {em['subject'][:60]}")
            summary = "\n".join(lines)

        return SubAgentResult(output=summary)

    async def get_digest(self, chat_id: int, since_days: int = 1):
        """
        Daily email digest — called from a scheduler.
        Fetches unread emails from the last N days and sends a summary.
        """
        emails, err = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: fetch_emails(
                limit=30, unread_only=True, since_days=since_days
            ),
        )

        if err or not emails:
            return

        email_text = "\n\n".join(
            f"From: {em['from'][:50]}\nSubject: {em['subject']}\n{em['body'][:300]}"
            for em in emails[:20]
        )

        prompt = [
            {
                "role": "system",
                "content": (
                    "Give a very short email digest. Max 10 bullets. "
                    "Focus on: job applications, bills, urgent items, important personal emails. "
                    "Skip newsletters. Format: 📬 Digest — N emails\n• bullet\n• bullet..."
                ),
            },
            {"role": "user", "content": email_text},
        ]
        digest = await self._llm_async(prompt, temperature=0.3)
        if digest:
            await self.send_to_telegram(chat_id, digest)


def create_draft(to_email: str, subject: str, body: str,
                 in_reply_to: str = "") -> Tuple[bool, str]:
    """Create a Gmail DRAFT via IMAP APPEND. NEVER sends — the draft lands
    in [Gmail]/Drafts for Owner to review and send himself. This is the
    safe counterpart to send_email (which auto-sends): the triage flow only
    ever drafts."""
    import time
    from email.mime.text import MIMEText

    if not GMAIL_USER or not GMAIL_PASSWORD:
        return False, "Gmail credentials not set (GMAIL_EMAIL / GMAIL_APP_PASSWORD)"
    try:
        msg = MIMEText(body, "plain", "utf-8")
        msg["From"] = GMAIL_USER
        msg["To"] = to_email
        msg["Subject"] = subject
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
            msg["References"] = in_reply_to
        imap = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
        imap.login(GMAIL_USER, GMAIL_PASSWORD)
        imap.append('"[Gmail]/Drafts"', "\\Draft",
                    imaplib.Time2Internaldate(time.time()), msg.as_bytes())
        imap.logout()
        logger.info("created Gmail draft to %s (%s)", to_email, subject)
        return True, "draft saved to Gmail Drafts"
    except Exception as e:  # noqa: BLE001
        logger.error("create_draft error: %s", e)
        return False, str(e)


def summarize_inbox(unread_only: bool = True, since_days: int = 3,
                    limit: int = 25, search_query: str = "",
                    from_sender: str = "") -> str:
    """Fetch + AI-summarise the inbox into one string (self-contained — no
    gateway/agent context needed, used by the check_email gateway skill).
    Groups urgent / work / bills / other; skips newsletters."""
    emails, err = fetch_emails(limit=limit, unread_only=unread_only,
                               since_days=since_days, search_query=search_query,
                               from_sender=from_sender)
    if err:
        return err
    if not emails:
        q = "unread " if unread_only else ""
        q += f"matching '{search_query}' " if search_query else ""
        return f"📭 No {q}emails in the last {since_days} days."

    listing = ""
    for i, em in enumerate(emails[:30]):
        mark = "🔴" if em["unread"] else "  "
        listing += (f"{i+1}. {mark} From: {em['from'][:50]}\n"
                    f"   Subject: {em['subject'][:80]}\n"
                    f"   Preview: {em['body'][:200]}\n\n")

    import requests
    out = ""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "messages": [
                {"role": "system", "content": (
                    "You are Owner's email assistant. Summarise the emails. "
                    "Group as 🔴 Urgent/Important, 💼 Work/Job, 💰 Bills/Payments, "
                    "📋 Other. Skip newsletters/promotions (just note how many). "
                    "1-2 lines per bullet, include the sender.")},
                {"role": "user", "content": f"{len(emails)} emails:\n\n{listing}"}],
                "stream": False, "options": {"temperature": 0.3, "num_ctx": 16384}},
            timeout=90)
        resp.raise_for_status()
        out = resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("summarize_inbox synth failed: %s", e)
    if not out:  # fallback: plain list
        out = "\n".join(
            f"{'🔴' if e['unread'] else '  '} {e['from'].split('<')[0].strip()[:28]}: "
            f"{e['subject'][:55]}" for e in emails[:15])
    n_unread = sum(1 for e in emails if e["unread"])
    return f"📬 **Inbox** — {len(emails)} emails ({n_unread} unread)\n\n{out}"


def send_email(to_email: str, subject: str, body: str) -> Tuple[bool, str]:
    """
    Send a secure email via Gmail SMTP (SSL).
    Supports HTML templates automatically if HTML markup is present in body.
    """
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    if not GMAIL_USER or not GMAIL_PASSWORD:
        return False, "Gmail credentials not set (GMAIL_EMAIL / GMAIL_APP_PASSWORD)"

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = GMAIL_USER
        msg["To"] = to_email

        # If it looks like HTML, send as html, otherwise send as plain text
        is_html = any(tag in body for tag in ("<html>", "</div>", "<p>", "<br>", "<table>", "<body>"))
        mime_type = "html" if is_html else "plain"
        msg.attach(MIMEText(body, mime_type, "utf-8"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(GMAIL_USER, GMAIL_PASSWORD)
            server.sendmail(GMAIL_USER, to_email, msg.as_string())
            
        logger.info(f"Successfully sent email to {to_email} with subject: {subject}")
        return True, "Email sent successfully!"
    except Exception as e:
        logger.error(f"SMTP send email error: {e}", exc_info=True)
        return False, str(e)


# Register
_gmail_agent = GmailAgent()
register(_gmail_agent)
