"""tools/n8n_tools.py — Zara ↔ n8n bridge.

n8n runs on this same Pi (systemd, http://localhost:5678). These tools
use its public REST API (X-N8N-API-KEY from the N8N_API_KEY env var,
set in .agent_env) to list workflows and fire webhook-triggered ones.

Only workflows that start with a Webhook trigger node can be run from
chat; that's n8n's supported way to invoke a workflow externally.
"""
from __future__ import annotations

import json
import logging
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

N8N_URL = os.environ.get("N8N_API_URL", "http://localhost:5678").rstrip("/")


def _key() -> str:
    return os.environ.get("N8N_API_KEY", "")


def _api(path: str, method: str = "GET", body: dict | None = None) -> dict:
    url = f"{N8N_URL}/api/v1{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data, method=method, headers={
        "X-N8N-API-KEY": _key(), "Content-Type": "application/json"})
    with urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def n8n_list_workflows_fn(args, *, ctx):
    """List the workflows in Owner's n8n instance."""
    if not _key():
        return "[error] N8N_API_KEY not set in the environment"
    try:
        flows = _api("/workflows?limit=100").get("data", [])
        if not flows:
            return ("(no workflows in n8n yet — Owner can build them at "
                    "http://192.168.0.2:5678)")
        return "\n".join(
            f"- {w['name']} (id={w['id']}, "
            f"{'active' if w.get('active') else 'inactive'})"
            for w in flows)
    except Exception as e:
        return f"[error] n8n unreachable: {e}"


def n8n_run_workflow_fn(args, *, ctx):
    """Trigger a webhook-triggered n8n workflow by name."""
    name = (args.get("name") or "").strip()
    if not name:
        return "[error] need a workflow name"
    if not _key():
        return "[error] N8N_API_KEY not set in the environment"
    try:
        flows = _api("/workflows?limit=100").get("data", [])
        low = name.lower()
        match = (next((w for w in flows if w["name"].lower() == low), None)
                 or next((w for w in flows if low in w["name"].lower()), None))
        if match is None:
            names = ", ".join(w["name"] for w in flows) or "(none)"
            return f"[error] no workflow named {name!r}. Available: {names}"
        wf = _api(f"/workflows/{match['id']}")
        hook = next((n for n in wf.get("nodes", [])
                     if n.get("type") == "n8n-nodes-base.webhook"), None)
        if hook is None:
            return (f"[error] workflow {match['name']!r} has no Webhook "
                    f"trigger, so it can't be run from chat. It runs on its "
                    f"own schedule/trigger inside n8n.")
        params = hook.get("parameters", {})
        path = params.get("path") or hook.get("webhookId")
        method = (params.get("httpMethod") or "GET").upper()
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
        with urlopen(req, timeout=60) as r:
            body = r.read().decode("utf-8", errors="replace").strip()
        return f"ran {match['name']!r} → {body[:800] or '(ok, no response body)'}"
    except HTTPError as he:
        if he.code == 404:
            return (f"[error] webhook not registered — the workflow is "
                    f"probably deactivated. Activate it in n8n first.")
        return f"[error] HTTP {he.code}: {he.read().decode(errors='replace')[:200]}"
    except Exception as e:
        return f"[error] {e}"
