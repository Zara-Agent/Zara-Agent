"""code_graph.py — Zara-native codebase knowledge graph (no third-party deps).

Parses the repo with Python's `ast` into a node/edge graph:

  nodes : modules (files), classes, functions/methods
  edges : contains (module→class/func), import (module→module),
          inherit (class→base), call (func→func, best-effort name match)

Plus "god nodes" (highest-degree symbols) and communities (top-level package).
The output shape matches the memory graph, so the same force-graph UI renders it:

    {"nodes":[{id,label,kind,group,size,god}], "edges":[{source,target,kind}],
     "groups":[...], "counts":{...}, "god_nodes":[...]}

Pure stdlib → runs identically on the desktop and on the phone. Best-effort:
unparseable/huge files degrade to a bare module node; nothing raises.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "env",
              "build", "dist", "platform-tools-latest-windows", ".b64stage",
              ".backups", "output", "legacy",
              # non-Zara repos that share the phone's $HOME (keep the graph to Zara)
              "ECC", "LLMs-from-scratch", "ai_repos", "tmp_unzip_agent",
              "zara_uploads", "files", "site-packages", ".cache", ".local"}
# extra dirs to skip, comma-separated, e.g. CODE_GRAPH_SKIP="foo,bar"
_SKIP_DIRS |= {d.strip() for d in os.environ.get("CODE_GRAPH_SKIP", "").split(",") if d.strip()}
_MAX_FILE_BYTES = 180_000     # parse cap; bigger files become a bare module node
_MAX_NODES = 900              # prune to keep the graph renderable


def find_repo_root(start: str | None = None) -> Path:
    p = Path(start or os.environ.get("ZARA_REPO_ROOT") or __file__).resolve()
    if p.is_file():
        p = p.parent
    for cand in [p, *p.parents]:
        if (cand / ".git").exists() or (cand / "AGENTS.md").exists():
            return cand
    return p.parent if p.name == "zara-desktop" else p


def _py_files(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        for f in filenames:
            if f.endswith(".py"):
                out.append(Path(dirpath) / f)
    return out


def _group_of(rel: str) -> str:
    parts = rel.split("/")
    return parts[0] if len(parts) > 1 else "(root)"


def _mod_name(rel: str) -> str:
    return rel[:-3].replace("/", ".")


def build_graph(root: str | None = None) -> dict:
    base = Path(root) if root else find_repo_root()
    files = _py_files(base)

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    name_index: dict[str, list[str]] = {}   # symbol name -> [node ids]
    mod_by_name: dict[str, str] = {}        # dotted module -> module node id
    func_calls: list[tuple[str, set]] = []  # (func_node_id, called_names)
    groups: set[str] = set()

    def add_node(nid, label, kind, group):
        if nid not in nodes:
            nodes[nid] = {"id": nid, "label": label, "kind": kind, "group": group, "size": 4}
        return nid

    def index(name, nid):
        name_index.setdefault(name, []).append(nid)

    for f in files:
        rel = str(f.relative_to(base)).replace(os.sep, "/")
        group = _group_of(rel)
        groups.add(group)
        mod_id = f"mod:{rel}"
        add_node(mod_id, rel.split("/")[-1], "module", group)
        nodes[mod_id]["label"] = rel.split("/")[-1]
        mod_by_name[_mod_name(rel)] = mod_id

        try:
            if f.stat().st_size > _MAX_FILE_BYTES:
                continue
            tree = ast.parse(f.read_text(errors="ignore"))
        except Exception:  # noqa: BLE001
            continue

        # imports
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module:
                edges.append({"source": mod_id, "target": "MOD:" + n.module, "kind": "import"})
            elif isinstance(n, ast.Import):
                for a in n.names:
                    edges.append({"source": mod_id, "target": "MOD:" + a.name, "kind": "import"})

        def walk_body(body, parent_id, cls_name=None):
            for node in body:
                if isinstance(node, ast.ClassDef):
                    cid = f"cls:{rel}:{node.name}"
                    add_node(cid, node.name, "class", group); index(node.name, cid)
                    edges.append({"source": parent_id, "target": cid, "kind": "contains"})
                    for b in node.bases:
                        bn = b.id if isinstance(b, ast.Name) else getattr(b, "attr", None)
                        if bn:
                            edges.append({"source": cid, "target": "SYM:" + bn, "kind": "inherit"})
                    walk_body(node.body, cid, node.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{cls_name}.{node.name}" if cls_name else node.name
                    fid = f"fn:{rel}:{qual}"
                    add_node(fid, qual, "function", group); index(node.name, fid)
                    edges.append({"source": parent_id, "target": fid, "kind": "contains"})
                    called = set()
                    for c in ast.walk(node):
                        if isinstance(c, ast.Call):
                            fn = c.func
                            nm = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
                            if nm and nm != node.name:
                                called.add(nm)
                    func_calls.append((fid, called))
        walk_body(tree.body, mod_id)

    # resolve symbolic targets (imports / inherit / calls) to real nodes
    resolved: list[dict] = []
    for e in edges:
        t = e["target"]
        if t.startswith("MOD:"):
            real = mod_by_name.get(t[4:]) or _best_mod(t[4:], mod_by_name)
            if real and real != e["source"]:
                resolved.append({"source": e["source"], "target": real, "kind": "import"})
        elif t.startswith("SYM:"):
            cand = name_index.get(t[4:])
            if cand:
                resolved.append({"source": e["source"], "target": cand[0], "kind": e["kind"]})
        else:
            resolved.append(e)
    # call edges (best-effort: unique name match only, to avoid a hairball)
    for fid, names in func_calls:
        for nm in names:
            cand = name_index.get(nm)
            if cand and len(cand) == 1 and cand[0] != fid:
                resolved.append({"source": fid, "target": cand[0], "kind": "call"})

    edges = _dedupe(resolved, set(nodes))
    _score(nodes, edges)
    nodes_list, edges = _prune(nodes, edges, _MAX_NODES)
    god = sorted(nodes_list, key=lambda n: n.get("deg", 0), reverse=True)[:12]
    return {
        "nodes": nodes_list,
        "edges": edges,
        "groups": sorted(groups),
        "god_nodes": [g["label"] for g in god],
        "counts": {"modules": sum(1 for n in nodes_list if n["kind"] == "module"),
                   "symbols": sum(1 for n in nodes_list if n["kind"] != "module"),
                   "edges": len(edges)},
    }


def _best_mod(dotted: str, mod_by_name: dict) -> str | None:
    # match by suffix: "core.config" → any module ending in that path
    tail = dotted.replace(".", "/")
    for name, nid in mod_by_name.items():
        if name == dotted or name.endswith("." + dotted.split(".")[-1]) and dotted.split(".")[0] in name:
            return nid
    for name, nid in mod_by_name.items():
        if name.endswith(dotted.split(".")[-1]):
            return nid
    return None


def _dedupe(edges, valid_ids):
    seen, out = set(), []
    for e in edges:
        if e["source"] not in valid_ids or e["target"] not in valid_ids:
            continue
        key = (e["source"], e["target"], e["kind"])
        if key in seen:
            continue
        seen.add(key); out.append(e)
    return out


def _score(nodes, edges):
    for n in nodes.values():
        n["deg"] = 0
    for e in edges:
        nodes[e["source"]]["deg"] += 1
        nodes[e["target"]]["deg"] += 1
    for n in nodes.values():
        n["size"] = 4 + min(n["deg"], 24) * 0.7
        n["god"] = False


def _prune(nodes, edges, cap):
    if len(nodes) <= cap:
        lst = list(nodes.values())
    else:
        keep = sorted(nodes.values(), key=lambda n: n["deg"], reverse=True)[:cap]
        kept = {n["id"] for n in keep}
        lst = keep
        edges = [e for e in edges if e["source"] in kept and e["target"] in kept]
    # tag god nodes
    for g in sorted(lst, key=lambda n: n["deg"], reverse=True)[:12]:
        g["god"] = True
    return lst, edges


def get_node(node_id: str, root: str | None = None) -> dict:
    """Source/docstring behind a code node (for click-to-inspect)."""
    base = Path(root) if root else find_repo_root()
    try:
        parts = node_id.split(":")          # mod:rel | cls:rel:Name | fn:rel:Qual
        kind = parts[0]
        rel = parts[1] if len(parts) > 1 else ""
        qual = parts[2] if len(parts) > 2 else ""
        path = base / rel
        src = path.read_text(errors="ignore")
        if kind == "mod":
            doc = ast.get_docstring(ast.parse(src)) or ""
            return {"label": rel, "text": doc or "(module — no docstring)", "kind": "module"}
        tree = ast.parse(src)
        target = qual.split(".")[-1] if qual else ""
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == target:
                doc = ast.get_docstring(n) or ""
                seg = ast.get_source_segment(src, n) or ""
                head = "\n".join(seg.splitlines()[:40])
                return {"label": qual, "text": (doc + "\n\n" if doc else "") + head, "kind": kind,
                        "file": rel}
        return {"label": qual or rel, "text": "", "error": "not found"}
    except Exception as e:  # noqa: BLE001
        return {"label": node_id, "text": "", "error": str(e)}


# ── cache + agent skills (so Zara herself can query her codebase) ────────────
_CACHE: dict = {"g": None}


def cached_graph(refresh: bool = False) -> dict:
    if refresh or _CACHE["g"] is None:
        _CACHE["g"] = build_graph()
    return _CACHE["g"]


def _neighbors(g: dict, nid: str) -> dict:
    callers, callees, contains = [], [], []
    label = {n["id"]: n["label"] for n in g["nodes"]}
    for e in g["edges"]:
        if e["target"] == nid and e["kind"] == "call":
            callers.append(label.get(e["source"], e["source"]))
        if e["source"] == nid and e["kind"] == "call":
            callees.append(label.get(e["target"], e["target"]))
        if e["target"] == nid and e["kind"] == "contains":
            contains.append(label.get(e["source"], e["source"]))
    return {"callers": callers[:12], "calls": callees[:12], "defined_in": contains[:1]}


def register(gw) -> None:
    """Add code-graph query tools to the gateway so Zara can reason about her
    own codebase (the 'graphify' capability, native)."""
    try:
        from gateway.skill import Skill
    except Exception:  # noqa: BLE001
        return

    def overview(args, *, ctx=None):
        g = cached_graph()
        return {"god_nodes": g["god_nodes"], "communities": g["groups"],
                "counts": g["counts"],
                "hint": "god_nodes = most-connected symbols; communities = top-level packages"}

    def find(args, *, ctx=None):
        q = (args.get("query") or "").lower().strip()
        g = cached_graph()
        hits = [{"label": n["label"], "kind": n["kind"], "module": n["group"],
                 "id": n["id"], "degree": n.get("deg", 0)}
                for n in g["nodes"] if q in n["label"].lower()]
        hits.sort(key=lambda h: h["degree"], reverse=True)
        return {"matches": hits[:20], "total": len(hits)}

    def explain(args, *, ctx=None):
        name = (args.get("name") or "").strip()
        g = cached_graph()
        node = next((n for n in g["nodes"] if n["label"] == name), None) \
            or next((n for n in g["nodes"] if name.lower() in n["label"].lower()), None)
        if not node:
            return {"error": f"no symbol '{name}' in the graph — try code_find first"}
        src = get_node(node["id"])
        return {"symbol": node["label"], "kind": node["kind"], "module": node["group"],
                "connections": _neighbors(g, node["id"]),
                "doc": src.get("text", "")[:1200]}

    specs = [
        ("code_overview", "High-level map of THIS codebase: god-nodes (most-connected "
         "symbols), communities (packages), and counts. Use before broad code searches.",
         {"properties": {}, "required": []}, overview),
        ("code_find", "Find symbols (modules/classes/functions) by name in the codebase "
         "graph, ranked by connectivity.",
         {"properties": {"query": {"type": "string"}}, "required": ["query"]}, find),
        ("code_explain", "Explain a code symbol: its module, callers/callees, and a "
         "source/docstring excerpt.",
         {"properties": {"name": {"type": "string"}}, "required": ["name"]}, explain),
    ]
    existing = {s.name for s in gw.registry.all()}
    for nm, desc, schema, fn in specs:
        if nm not in existing:
            gw.registry.add(Skill(nm, desc, schema, fn, category="codebase",
                                  always_on=True, tags=["code", "graph"]))


if __name__ == "__main__":
    import json
    g = build_graph()
    print(json.dumps(g["counts"]))
    print("groups:", g["groups"])
    print("god nodes:", g["god_nodes"])
