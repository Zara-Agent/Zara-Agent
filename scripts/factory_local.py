"""Fixed local actions on shorts-factory for Rhea (2026-11-06 security review).

    jobs             list recent jobs
    backlog          list pending backlog
    queue "<topic>"  add one backlog topic (manga: <Series>|ch<N> only)
    run              start one produce run
Nothing else; no arbitrary URLs or bodies."""
import json, re, sys, urllib.request

BASE = "http://127.0.0.1:7123"


def _req(path, data=None):
    req = urllib.request.Request(BASE + path, method="POST" if data is not None else "GET",
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3000 if path == "/api/run" else 30) as r:
        return r.read().decode()


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "jobs":
        print(_req("/api/jobs"))
    elif cmd == "backlog":
        import sqlite3
        c = sqlite3.connect("file:/home/user/storage/shorts-factory/data/jobs.db?mode=ro", uri=True)
        for r in c.execute("select id, topic, status from backlog where status='pending' order by id"):
            print(*r, sep=" | ")
    elif cmd == "queue" and len(argv) == 3 and re.fullmatch(r"manga: [^|\n]{2,80}(\|ch\d+(\.\d+)?)?", argv[2]):
        print(_req("/api/backlog", {"topic": argv[2], "source": "manual"}))
    elif cmd == "run":
        print(_req("/api/run", {}))
    else:
        print(__doc__); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
