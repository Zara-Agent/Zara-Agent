"""sentinel_event.py — change classifier + reporter for zara-sentinel.

Called by the n8n zara-sentinel workflow (via Execute Command) when the
Local File Trigger or GitHub trigger fires, and by the 3-min reconcile
sweep. Pure functions (classify, make_report, ast_check, _hash_file,
_reconcile, append_ledger) are importable by pytest; main() is a thin
CLI wrapper.

Contract: on a path/upstream event this script appends ONE JSON line to
the ledger (ZARA_SENTINEL_LEDGER, default ~/zara/files/.runtime/changes.jsonl)
and prints {"page": bool, "class": str, "report": str} on stdout for
n8n's IF/Telegram branch. It NEVER imports or touches the live gateway
registry — adoption is the gateway's job (gateway/sentinel_consume.py).

See ~/docs/superpowers/specs/2026-08-12-zara-sentinel-design.md.
"""
from __future__ import annotations
import ast, argparse, hashlib, json, os, pathlib, sys, time, uuid, urllib.error, urllib.request

# high-signal classes that page Owner via n8n's Telegram node
PAGE_CLASSES = {"new_skill", "code_break", "upstream_release"}

DEFAULT_LEDGER = os.path.expanduser("~/zara/files/.runtime/changes.jsonl")
DEFAULT_HASHDB = os.path.expanduser("~/zara/files/.runtime/sentinel_hashes.json")
_FILES_ROOT = os.path.expanduser("~/zara/files")

_WATCH_ROOTS = [
    os.path.join(_FILES_ROOT, "gateway"),
    os.path.join(_FILES_ROOT, "tools"),
    os.path.join(_FILES_ROOT, "core"),
    os.path.join(_FILES_ROOT, ".memory/bootstrap"),
]
_IGNORE_SUFFIX = (".bak", ".pyc", ".swp", ".swx", "~")
_IGNORE_DIR = {"__pycache__", ".runtime", ".git"}


# ── pure: classify ───────────────────────────────────────────────────────
def classify(path: str, kind: str) -> str:
    """Map a filesystem event (relative path + create|modify|delete) to a class."""
    p = path.replace("\\", "/")
    if p == "tools/free_api.py":
        return "free_api_spec"
    if p.startswith("tools/") and p.endswith("_skill.py"):
        return "new_skill" if kind == "create" else "edited_skill"
    if p == "core/config.py":
        return "config_edit"
    if p == "core/system_prompt.py":
        return "prompt_edit"
    if p.startswith(".memory/bootstrap/") and p.endswith(".md"):
        return "bootstrap_fact"
    if p.endswith(".py"):
        return "code_edit"
    # non-python under a watched tree: report it, don't silently drop
    return "code_edit"


# ── pure: make_report ────────────────────────────────────────────────────
def make_report(cls: str, path: str, *, old_ref=None, new_ref=None,
                repo: str = "", tag: str = "") -> str:
    """Deterministic one-line 'this happened' report."""
    if cls == "upstream_release":
        return f"upstream: {repo} {tag} — new release."
    if cls == "upstream_commit":
        ref = (new_ref or "")[:8]
        return f"upstream: {repo} — new commit {ref}." if ref else f"upstream: {repo} — new commit."
    if cls == "code_break":
        return f"broken: {path} — failed ast.parse, NOT adopted."
    if cls == "new_skill":
        return f"new skill live: {path} — you can call it now."
    if cls == "edited_skill":
        return f"edited skill: {path} — reloaded."
    if cls == "free_api_spec":
        return "edited: tools/free_api.py — SPECs re-scanned, new ones live."
    if cls == "config_edit":
        return f"edited: {path} — config changed (restart may be needed)."
    if cls == "prompt_edit":
        return f"edited: {path} — system prompt changed (restart to apply)."
    if cls == "bootstrap_fact":
        return f"edited: {path} — bootstrap fact (read fresh next ping anyway)."
    return f"edited: {path}"


# ── pure: ast_check ──────────────────────────────────────────────────────
def ast_check(path: str) -> bool:
    """True if the file parses as valid Python (or is missing/non-.py).
    False only on a concrete SyntaxError in an existing .py file."""
    try:
        src = pathlib.Path(path).read_text(encoding="utf-8")
    except OSError:
        return True
    try:
        ast.parse(src, filename=path)
        return True
    except SyntaxError:
        return False


# ── pure: hashing + reconcile ────────────────────────────────────────────
def _hash_file(path: str):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _record_hash(db_path: str, abs_path: str, kind: str) -> None:
    """Sync one file's hash into the hash db so the next _reconcile
    doesn't re-emit it as a change. Used by the CLI --path branch (which
    n8n's Execute Command runs): without this, the @every 3m sweep would
    re-detect the same file and page a second time (double page). delete
    drops the key; create/modify writes the current hash; a missing file
    is treated like delete. Never raises."""
    try:
        db = json.load(open(db_path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        db = {}
    if kind == "delete":
        db.pop(abs_path, None)
    else:
        h = _hash_file(abs_path)
        if h is not None:
            db[abs_path] = h
        else:
            db.pop(abs_path, None)
    try:
        json.dump(db, open(db_path, "w", encoding="utf-8"))
    except OSError:
        pass


def _reconcile(db_path: str) -> list[dict]:
    """Hash all watched files, diff vs the hash db, return ledger entries for
    changes. Updates the db in place. Entries are returned (not appended) —
    the caller appends. Idempotent: a second run with no changes returns []."""
    try:
        db = json.load(open(db_path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        db = {}
    current: dict[str, str] = {}
    events: list[dict] = []
    for root in _WATCH_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIR]
            for fn in filenames:
                if fn.endswith(_IGNORE_SUFFIX):
                    continue
                p = os.path.join(dirpath, fn)
                h = _hash_file(p)
                if h is None:
                    continue
                current[p] = h
                old = db.get(p)
                if old is None:
                    kind = "create"
                elif old != h:
                    kind = "modify"
                else:
                    continue
                rel = os.path.relpath(p, _FILES_ROOT)
                cls = classify(rel, kind)
                if rel.endswith(".py") and not ast_check(p):
                    cls = "code_break"
                events.append({"class": cls, "path": rel,
                               "report": make_report(cls, rel)})
    json.dump(current, open(db_path, "w", encoding="utf-8"))
    return events


# ── ledger ───────────────────────────────────────────────────────────────
def append_ledger(entry: dict, ledger_path: str) -> None:
    """Append one JSON line to the ledger. Fills id/ts/consumed if absent.
    Creates the parent dir. Single append-mode write call."""
    os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
    full = {
        "id": entry.get("id") or uuid.uuid4().hex[:12],
        "ts": entry.get("ts") or time.time(),
        "consumed": entry.get("consumed", False),
    }
    for k, v in entry.items():
        if k not in full:
            full[k] = v
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(full, ensure_ascii=False) + "\n")


# ── event → ledger entry ─────────────────────────────────────────────────
def _event_to_entry(path: str, kind: str, repo: str, ref: str,
                    etype: str, tag: str, rel_path: str = "") -> dict:
    """Build a ledger entry. `path` is absolute (for ast_check); `rel_path`
    is what we store in the ledger (relative to ~/zara/files)."""
    if repo:
        cls = "upstream_release" if etype == "release" else "upstream_commit"
        return {"class": cls, "path": "", "repo": repo, "tag": tag,
                "new_ref": ref, "report": make_report(cls, "", repo=repo,
                                                       tag=tag, new_ref=ref)}
    cls = classify(rel_path or path, kind)
    if (rel_path or path).endswith(".py") and not ast_check(path):
        cls = "code_break"
    store = rel_path or path
    return {"class": cls, "path": store, "report": make_report(cls, store)}


# ── paging (Telegram push for high-signal classes) ────────────────────
_PAGE_API = "https://api.telegram.org/bot{token}/sendMessage"


def page_events(events, *, token=None, chat_id=None) -> int:
    """Push a Telegram alert for each high-signal event (PAGE_CLASSES),
    reusing the watchdog telemetry bot creds (TELEMETRY_BOT_TOKEN /
    TELEMETRY_CHAT_ID from the env). stdlib-only (urllib) so it runs under
    the system python. Never raises; no-op (returns 0) if creds are missing
    so a mis-config degrades gracefully. Returns the number of pages sent.
    Used by the cron sweep AND the CLI (which n8n's Execute Command runs)."""
    token = token or os.environ.get("TELEMETRY_BOT_TOKEN", "")
    chat_id = chat_id or os.environ.get("TELEMETRY_CHAT_ID", "")
    if not token or not chat_id:
        return 0
    sent = 0
    for e in events:
        if e.get("class") not in PAGE_CLASSES:
            continue
        text = f"\U0001F4E3 [sentinel] {e.get('class')}: {e.get('report', '')}"
        try:
            body = json.dumps({"chat_id": chat_id, "text": text,
                                "disable_web_page_preview": True}).encode("utf-8")
            req = urllib.request.Request(_PAGE_API.format(token=token), data=body,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= resp.status < 300:
                    sent += 1
        except (urllib.error.URLError, TimeoutError, OSError):
            pass  # never raise on a failed page
    return sent


# ── CLI ──────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sentinel_event.py")
    ap.add_argument("--path", help="relative path (under ~/zara/files) of the changed file")
    ap.add_argument("--kind", default="modify", help="create|modify|delete")
    ap.add_argument("--upstream", help="owner/repo for upstream events")
    ap.add_argument("--ref", default="", help="new sha/ref")
    ap.add_argument("--type", default="commit", help="release|commit")
    ap.add_argument("--tag", default="", help="release tag")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--reconcile", action="store_true")
    ap.add_argument("--no-page", action="store_true",
                    help="skip the Telegram push for high-signal events")
    args = ap.parse_args(argv)

    if args.self_test:
        import tempfile
        entry = _event_to_entry("", "create", None, None, None, None,
                                rel_path="tools/selftest_skill.py")
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            append_ledger(entry, tf.name)
        print(json.dumps({"page": entry["class"] in PAGE_CLASSES,
                          "class": entry["class"], "report": entry["report"]}))
        return 0

    if args.reconcile:
        db = os.environ.get("ZARA_SENTINEL_HASHDB", DEFAULT_HASHDB)
        events = _reconcile(db)
        ledger = os.environ.get("ZARA_SENTINEL_LEDGER", DEFAULT_LEDGER)
        for e in events:
            append_ledger(e, ledger)
        if not args.no_page:
            page_events(events)
        print(json.dumps({"page": False, "class": "reconcile",
                          "report": f"reconcile: {len(events)} change(s)"}))
        return 0

    if not args.path and not args.upstream:
        print(json.dumps({"page": False, "class": "noop", "report": "no event"}))
        return 0

    ledger = os.environ.get("ZARA_SENTINEL_LEDGER", DEFAULT_LEDGER)
    hashdb = os.environ.get("ZARA_SENTINEL_HASHDB", DEFAULT_HASHDB)
    if args.upstream:
        entry = _event_to_entry("", "", args.upstream, args.ref, args.type, args.tag)
    else:
        full = os.path.join(_FILES_ROOT, args.path)
        entry = _event_to_entry(full, args.kind, None, None, None, None,
                                rel_path=args.path)
        _record_hash(hashdb, full, args.kind)
    append_ledger(entry, ledger)
    if not args.no_page:
        page_events([entry])
    print(json.dumps({"page": entry["class"] in PAGE_CLASSES,
                      "class": entry["class"], "report": entry["report"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())