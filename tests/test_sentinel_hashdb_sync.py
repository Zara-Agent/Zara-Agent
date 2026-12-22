"""Tests for _record_hash + the --path CLI branch hashdb sync.

The key invariant: after the --path CLI records an event for a file, the next
_reconcile must NOT re-emit that file as a change — otherwise n8n's instant
push + the @every 3m sweep would both page (double page).

Run on the Pi: cd ~/zara/files && AGENT_DATA_DIR=/tmp/zara_test_data \
    python3 -m pytest tests/test_sentinel_hashdb_sync.py -v
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.sentinel_event as se


def _patch_roots(monkeypatch, root):
    """Point the watcher at a temp root and _FILES_ROOT at its parent."""
    monkeypatch.setattr(se, "_WATCH_ROOTS", [root], raising=False)
    monkeypatch.setattr(se, "_FILES_ROOT", os.path.dirname(root), raising=False)
    monkeypatch.setenv("ZARA_SENTINEL_HASHDB",
                       os.path.join(root, "hashdb.json"))
    monkeypatch.setenv("ZARA_SENTINEL_LEDGER",
                       os.path.join(root, "ledger.jsonl"))


def test_record_hash_writes_current_hash(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("print(1)\n")
    dbp = str(tmp_path / "db.json")
    se._record_hash(dbp, str(f), "modify")
    db = json.load(open(dbp))
    assert db[str(f)] == se._hash_file(str(f))


def test_record_hash_delete_removes_key(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("print(1)\n")
    dbp = str(tmp_path / "db.json")
    se._record_hash(dbp, str(f), "modify")          # seed the key
    se._record_hash(dbp, str(f), "delete")           # then delete
    db = json.load(open(dbp))
    assert str(f) not in db


def test_record_hash_missing_file_removes_key(tmp_path):
    f = tmp_path / "gone.py"                          # never created
    dbp = str(tmp_path / "db.json")
    json.dump({str(f): "stale"}, open(dbp, "w"))
    se._record_hash(dbp, str(f), "modify")           # file absent -> pop
    db = json.load(open(dbp))
    assert str(f) not in db


def test_record_hash_never_raises_on_bad_db(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("print(1)\n")
    dbp = str(tmp_path / "db.json")
    open(dbp, "w").write("not json at all")          # corrupt db
    se._record_hash(dbp, str(f), "modify")           # must not raise
    db = json.load(open(dbp))
    assert db[str(f)] == se._hash_file(str(f))


def test_path_cli_then_reconcile_no_double_detect(monkeypatch, tmp_path):
    """The integration test: --path records the hash, so _reconcile skips it.
    Proves n8n instant push + sweep don't both page the same change."""
    root = tmp_path / "tools"
    root.mkdir()
    f = root / "new_skill.py"
    f.write_text("def run(): pass\n")
    _patch_roots(monkeypatch, str(root))

    # 1. seed the hashdb via a reconcile (file is 'current')
    se._reconcile(os.environ["ZARA_SENTINEL_HASHDB"])

    # 2. modify the file
    f.write_text("def run(): return 2\n")

    # 3. --path CLI records the event (and syncs the hash)
    rc = se.main(["--path", "tools/new_skill.py", "--kind", "modify",
                  "--no-page"])
    assert rc == 0

    # 4. now the sweep runs — it must NOT re-emit this file as a change
    events = se._reconcile(os.environ["ZARA_SENTINEL_HASHDB"])
    rels = [e["path"] for e in events]
    assert "tools/new_skill.py" not in rels, (
        f"double-detect: sweep re-emitted after --path sync: {rels}")


def test_path_cli_create_then_reconcile_no_double_detect(monkeypatch, tmp_path):
    """Same invariant but for a brand-new file (kind=create) the sweep hasn't
    seen: --path records the hash, _reconcile must not re-emit as 'create'."""
    root = tmp_path / "tools"
    root.mkdir()
    f = root / "brand_new.py"
    f.write_text("def run(): pass\n")
    _patch_roots(monkeypatch, str(root))

    # empty hashdb (sweep has never run) — first reconcile WOULD detect create.
    # but --path records it first:
    rc = se.main(["--path", "tools/brand_new.py", "--kind", "create",
                  "--no-page"])
    assert rc == 0

    events = se._reconcile(os.environ["ZARA_SENTINEL_HASHDB"])
    rels = [e["path"] for e in events]
    assert "tools/brand_new.py" not in rels, (
        f"double-detect on create: {rels}")