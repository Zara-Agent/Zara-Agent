"""tools/n8n_tools.py — Zara ↔ n8n bridge.

n8n runs on this same Pi (systemd, http://localhost:5678). These tools
let Zara:
  • list installed workflows (with their trigger type)
  • fire webhook-triggered workflows by name
  • auto-send files returned in the workflow's response
  • create new workflows (JSON) and import them into n8n

The point: a NEW n8n workflow + a paragraph in tools.md is all it takes
for Zara to start firing it from chat. She teaches herself the new
capability as you add it.

The n8n public REST API needs an API key in N8N_API_KEY (set in
.agent_env). For webhook URLs (which is what n8n_run_workflow hits)
the key is NOT needed — those are open by n8n's design.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

N8N_URL = os.environ.get("N8N_API_URL", "http://localhost:5678").rstrip("/")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _key() -> str:
    return os.environ.get("N8N_API_KEY", "")


def _api(path: str, method: str = "GET", body: dict | None = None) -> dict:
    """Talk to n8n's REST API. Needs N8N_API_KEY."""
    url = f"{N8N_URL}/api/v1{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data, method=method, headers={
        "X-N8N-API-KEY": _key(), "Content-Type": "application/json"})
    with urlopen(req, timeout=15) as r:
        raw = r.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}


def _resolve_workflow(name: str) -> tuple:
    """Find a workflow by name (exact, then fuzzy). Returns (match, all)."""
    flows = _api("/workflows?limit=200").get("data", [])
    low = name.lower().strip()

    # Separator-insensitive comparison. Workflow names are written for humans
    # ("Resume Update") while callers ask for slugs ("resume-update") -- and a
    # plain substring test bridges neither, because "resume-update" is not a
    # substring of "resume update". That mismatch made the always-on
    # update_latex_resume skill unreachable even after its workflow existed.
    def _slug(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    want = _slug(name)
    match = (next((w for w in flows if w["name"].lower() == low), None)
             or next((w for w in flows if _slug(w["name"]) == want), None)
             or next((w for w in flows if low in w["name"].lower()), None)
             or next((w for w in flows if want and want in _slug(w["name"])), None))
    return match, flows


def _last_execution_error(workflow_id: str) -> str:
    """The error message from this workflow's most recent failed execution.

    Best-effort: used only to turn n8n's opaque 500 into something actionable,
    so any failure here just means the caller falls back to the raw HTTP text.
    """
    try:
        data = _api(f"/executions?workflowId={workflow_id}&limit=3"
                    f"&status=error&includeData=true").get("data", [])
        for ex in data:
            err = ((ex.get("data") or {}).get("resultData") or {}).get("error") or {}
            msg = err.get("message")
            if msg:
                node = err.get("node")
                node = node.get("name") if isinstance(node, dict) else node
                return f"{msg}" + (f" (node: {node})" if node else "")
    except Exception:
        logger.debug("could not read last execution error", exc_info=True)
    return ""


def _trigger_type(wf: dict) -> str:
    """Return the trigger type: 'webhook' | 'schedule' | 'manual' | 'other'.

    A workflow may carry SEVERAL triggers (Job Scan — Global Boards runs on a
    6-hourly schedule *and* exposes a webhook so Zara can fire it from chat).
    Webhook therefore wins over everything: it's the only one that answers the
    "can I run this on demand?" question this is used for. Scanning node-by-node
    and returning on the first match got this wrong whenever the schedule
    trigger happened to be earlier in the array, which made chat-firable
    workflows look unfirable.
    """
    types = [n.get("type", "") for n in wf.get("nodes", [])]
    if any("webhook" in t for t in types):
        return "webhook"
    if any("schedule" in t or "cron" in t for t in types):
        return "schedule"
    if any("manual" in t or "form" in t for t in types):
        return "manual"
    return "other"


# ---------------------------------------------------------------------------
# listing
# ---------------------------------------------------------------------------

def n8n_list_workflows_fn(args, *, ctx):
    """List the workflows in n8n. Shows trigger type so Zara knows what's fire-able from chat."""
    if not _key():
        return "[error] N8N_API_KEY not set in the environment"
    try:
        flows = _api("/workflows?limit=200").get("data", [])
        if not flows:
            return ("(no workflows in n8n yet — build them at "
                    "http://192.168.0.2:5678)")
        out = []
        for w in flows:
            trig = _trigger_type(w)
            fireable = "🔥 chat-firable" if trig == "webhook" else f"⏱ {trig}"
            out.append(
                f"- {w['name']} (id={w['id']}, "
                f"{'active' if w.get('active') else 'inactive'}, {fireable})"
            )
        return "\n".join(out)
    except Exception as e:
        return f"[error] n8n unreachable: {e}"


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------

def _send_file_to_ctx(ctx, file_path: str, caption: str = "") -> str:
    """If ctx has a chat_id, send the file via the Telegram client."""
    try:
        import importlib
        client = getattr(importlib.import_module("core.android_agent"),
                         "telethon_client", None)
        if client is None:
            return ""
        chat_id = getattr(ctx, "chat_id", None)
        if chat_id is None:
            return ""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        if loop.is_running():
            asyncio.create_task(client.send_file(chat_id, file_path,
                                                 caption=caption or None))
            return f" (file {file_path} queued for delivery)"
        else:
            loop.run_until_complete(
                client.send_file(chat_id, file_path, caption=caption or None)
            )
            return f" (sent {file_path})"
    except Exception as e:
        logger.warning(f"n8n: file send failed: {e}")
        return f" (file at {file_path}, send failed: {e})"


def n8n_run_workflow_fn(args, *, ctx):
    """Trigger a webhook-triggered n8n workflow by name.

    If the workflow's JSON response includes 'pdf_path' or 'file_path',
    the file is auto-sent to the current chat. Other fields are surfaced
    so you can see the result.
    """
    name = (args.get("name") or "").strip()
    if not name:
        return "[error] need a workflow name (or run n8n_list_workflows to see what's there)"
    if not _key():
        return "[error] N8N_API_KEY not set in the environment"

    try:
        match, all_flows = _resolve_workflow(name)
        if match is None:
            avail = ", ".join(w["name"] for w in all_flows) or "(none yet)"
            return (f"[error] no workflow named {name!r}. Available: {avail}\n"
                    f"Tip: only 🔥 chat-firable workflows (with a Webhook trigger) can run from chat.")
        wf_full = _api(f"/workflows/{match['id']}")
        trig = _trigger_type(wf_full)
        if trig != "webhook":
            return (f"[error] {match['name']!r} has a '{trig}' trigger, "
                    f"not a Webhook — can't fire it from chat. It runs on its "
                    f"own schedule inside n8n.")

        hook = next(n for n in wf_full.get("nodes", [])
                    if "webhook" in n.get("type", ""))
        path = hook.get("parameters", {}).get("path") or hook.get("webhookId")
        method = (hook.get("parameters", {}).get("httpMethod") or "GET").upper()

        payload = args.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                payload = {"message": payload}
        data = (json.dumps(payload or {}).encode("utf-8")
                if method != "GET" else None)
        req = Request(f"{N8N_URL}/webhook/{path}", data=data, method=method,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as r:
            body = r.read().decode("utf-8", errors="replace").strip()

        # Parse the response so we can auto-send files
        sent_note = ""
        try:
            resp = json.loads(body)
            if isinstance(resp, dict):
                file_path = resp.get("pdf_path") or resp.get("file_path")
                if file_path and os.path.exists(file_path):
                    caption = resp.get("summary", f"📄 {os.path.basename(file_path)}")
                    sent_note = _send_file_to_ctx(ctx, file_path, caption=caption)
                keys = {k: v for k, v in resp.items()
                        if k in ("ok", "summary", "archive_path", "applied_count",
                                 "failed_count", "error")}
                summary = ", ".join(f"{k}={v}" for k, v in keys.items() if v is not None)
                if not summary:
                    summary = body[:400]
            else:
                summary = body[:400]
        except json.JSONDecodeError:
            summary = body[:400]

        return f"ran {match['name']!r}{sent_note} → {summary or '(ok, no body)'}"
    except HTTPError as he:
        if he.code == 404:
            return (f"[error] webhook not registered — {match['name']!r} is "
                    f"probably deactivated. Activate it in n8n first "
                    f"(toggle the workflow to Active, then save).")
        raw = he.read().decode(errors="replace")[:400]
        if he.code == 500:
            # n8n answers a workflow-side exception with a bare
            # {"message":"Error in workflow"}, which says nothing about WHY.
            # The real reason is on the execution record -- usually the
            # workflow's own input validation rejecting an empty payload
            # (2026-08-06: Resume Tailor was fired with no body and reported
            # 'no job_url / jd_text / link found in the request' internally,
            # while chat only ever saw "Error in workflow").
            detail = _last_execution_error(match["id"])
            if detail:
                return (f"[error] {match['name']!r} failed: {detail}\n"
                        f"That's the workflow's own error — it usually means the "
                        f"payload was missing a required field. Pass it via "
                        f"payload={{...}}.")
        return f"[error] HTTP {he.code}: {raw[:200]}"
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# updating the resume (chat-driven, via n8n)
# ---------------------------------------------------------------------------

def update_latex_resume_fn(args, *, ctx):
    """Update Owner's LaTeX resume from a free-text instruction and send the new PDF.

    The n8n workflow `resume-update` parses your instruction with Ollama,
    patches resume.tex, rebuilds the PDF with tectonic, and returns the new
    path. This tool just fires it.

    Use this when the user says things like "add my new role at Anthropic",
    "I shipped X at Y", "change the Rinex bullet to mention YOLOv11", "drop
    the courses line", etc. For structured field updates (phone, email,
    summary) the older update_resume tool still works.
    """
    instruction = (args.get("instruction") or args.get("message") or "").strip()
    if not instruction:
        return "[error] tell me what to change in your resume"

    inner = n8n_run_workflow_fn(
        {"name": "resume-update", "payload": {"user_message": instruction}},
        ctx=ctx,
    )
    return inner


# ---------------------------------------------------------------------------
# creating new n8n workflows
# ---------------------------------------------------------------------------

def n8n_create_workflow_fn(args, *, ctx):
    """Create a new n8n workflow from a workflow-JSON definition and import it.

    Pass `workflow_json` (the full n8n workflow JSON, same shape as the
    Import-from-File option in the n8n UI). Validates that the JSON has at
    least one Webhook node (otherwise it's not runnable from chat), then
    POSTs it to n8n's REST API. By default the workflow is created
    INACTIVE — Owner has to activate it in the n8n UI (safety: no surprise
    running automations).

    To test: pass `activate=True` to also flip the workflow active after import.
    """
    wf_json_raw = args.get("workflow_json")
    if not wf_json_raw:
        return ("[error] pass workflow_json (the full n8n workflow JSON; "
                "same shape as the n8n UI Import-from-File accepts).")
    if not _key():
        return "[error] N8N_API_KEY not set in the environment"
    activate = bool(args.get("activate", False))

    if isinstance(wf_json_raw, str):
        try:
            wf = json.loads(wf_json_raw)
        except json.JSONDecodeError as e:
            return f"[error] workflow_json is not valid JSON: {e}"
    else:
        wf = dict(wf_json_raw)

    if not isinstance(wf, dict):
        return "[error] workflow_json must be a JSON object"
    if not wf.get("name"):
        return "[error] workflow_json missing 'name'"
    if not isinstance(wf.get("nodes"), list) or not wf["nodes"]:
        return "[error] workflow_json has no nodes"
    if not any("webhook" in n.get("type", "") for n in wf["nodes"]):
        return ("[error] workflow_json has no Webhook trigger — only Webhook-"
                "triggered workflows are runnable from chat. Add a Webhook "
                "node as the first node, or this is the wrong tool.")

    hook = next((n for n in wf["nodes"] if "webhook" in n.get("type", "")), None)
    hook_path = hook.get("parameters", {}).get("path") if hook else None
    if not hook_path:
        return "[error] the Webhook node needs a 'path' parameter set (e.g. 'my-thing')"

    # Default: create INACTIVE. n8n's POST /workflows rejects the `active` field
    # as read-only (HTTP 400 "request/body/active is read-only"). New workflows
    # default to active=false anyway, so just strip it if the caller set it.
    wf.pop("active", None)
    wf.setdefault("settings", {})
    wf["settings"].setdefault("executionOrder", "v1")

    try:
        created = _api("/workflows", method="POST", body=wf)
        new_id = created.get("id")
        if not new_id:
            return f"[error] n8n returned no id: {created}"
        out = (f"✅ created workflow {wf['name']!r} (id={new_id}, path=/webhook/{hook_path}). "
               f"It is INACTIVE — open n8n, review it, and toggle it to Active. "
               f"Then n8n_run_workflow(name='{wf['name']}') fires it from chat.")

        if activate:
            _api(f"/workflows/{new_id}/activate", method="POST")
            out += "\n(also activated.)"

        return out
    except HTTPError as he:
        body = he.read().decode(errors="replace")[:400]
        return f"[error] n8n rejected the workflow (HTTP {he.code}): {body}"
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"
