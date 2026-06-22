#!/usr/bin/env python3
"""
AI Resume Tailor - Customizes resume bullets to match job descriptions.
Uses OpenRouter API and python-docx.
"""

import argparse
import os
import sys
from docx import Document


def read_docx(path: str) -> str:
    """Extract text from a .docx file."""
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def write_docx(path: str, content: str) -> None:
    """Write content to a .docx file."""
    doc = Document()
    for line in content.split("\n"):
        doc.add_paragraph(line)
    doc.save(path)


def tailor_resume(resume_text: str, job_desc: str, api_key: str) -> str:
    """Send resume and job description to OpenRouter for tailoring."""
    import requests

    system_prompt = (
        "You are an expert resume writer. Tailor the provided resume "
        "to better match the job description. Keep the structure similar, "
        "but rewrite bullet points to emphasize relevant skills and "
        "achievements using keywords from the job description. Be concise, "
        "professional, and results-oriented. Output only the tailored resume."
    )

    user_prompt = f"""RESUME:
{resume_text}

JOB DESCRIPTION:
{job_desc}

Please tailor this resume to the job description above."""

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(
        description="Tailor a resume to match a job description using AI."
    )
    parser.add_argument("resume", help="Path to input resume (.docx)")
    parser.add_argument("--job", "-j", required=True, help="Path to job description (.txt or .docx)")
    parser.add_argument("--output", "-o", default="tailored_resume.docx", help="Output file path")
    parser.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY"), help="OpenRouter API key")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: OPENROUTER_API_KEY not set. Pass --api-key or set env var.")
        sys.exit(1)

    print(f"Reading resume: {args.resume}")
    resume_text = read_docx(args.resume)

    print(f"Reading job description: {args.job}")
    if args.job.endswith(".docx"):
        job_text = read_docx(args.job)
    else:
        with open(args.job, "r", encoding="utf-8") as f:
            job_text = f.read()

    print("Tailoring resume with AI...")
    tailored = tailor_resume(resume_text, job_text, args.api_key)

    print(f"Saving to: {args.output}")
    write_docx(args.output, tailored)
    print("Done! Review your tailored resume.")


if __name__ == "__main__":
    main()
