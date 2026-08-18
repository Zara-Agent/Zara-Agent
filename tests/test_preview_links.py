"""tests/test_preview_links.py — visual artifacts get a render link.

Agents produce pages. Delivery only ever made a DOWNLOAD link, and
downloading an .html on a phone saves a file the user cannot open — so
every page an agent built arrived effectively invisible. The work was done
and unseeable, which is the same shape as the CBZ that was never sent: a
real artifact that never reached him.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AGENT_DATA_DIR", tempfile.mkdtemp())

from core import filelinks as F  # noqa: E402


def _mk(name, size=4096):
    p = Path(tempfile.mkdtemp()) / name
    p.write_bytes(b"x" * size)
    return p


# ── what counts as previewable ─────────────────────────────────────────────

def test_pages_and_images_are_previewable():
    for n in ("index.html", "page.htm", "chart.svg", "shot.png",
              "photo.jpg", "photo.jpeg", "anim.gif", "pic.webp", "doc.pdf"):
        assert F.is_previewable(_mk(n)) is True, n


def test_non_visual_artifacts_are_not():
    """A .cbz or .zip has nothing to render — a download is the right link."""
    for n in ("manga.cbz", "bundle.zip", "data.csv", "script.py",
              "notes.md", "out.json", "log.txt"):
        assert F.is_previewable(_mk(n)) is False, n


def test_small_files_are_not_previewed():
    """Owner asked for previews on real deliverables, not small things."""
    assert F.is_previewable(_mk("stub.html", size=100)) is False
    assert F.is_previewable(_mk("real.html", size=4096)) is True


def test_sensitive_paths_are_never_previewable():
    """Inline rendering is a bigger capability than download; the memory
    stores and creds must not leak through the new route either."""
    d = Path(tempfile.mkdtemp()) / "zara_memory"
    d.mkdir(parents=True)
    p = d / "leak.html"
    p.write_bytes(b"x" * 4096)
    assert F.is_previewable(p) is False


def test_missing_file_is_not_previewable():
    assert F.is_previewable(Path("/nope/missing.html")) is False


def test_directory_is_not_previewable():
    assert F.is_previewable(Path(tempfile.mkdtemp())) is False


# ── inline content types ───────────────────────────────────────────────────

def test_inline_type_allowlist():
    assert F.content_type_for(Path("a.html")).startswith("text/html")
    assert F.content_type_for(Path("a.svg")) == "image/svg+xml"
    assert F.content_type_for(Path("a.pdf")) == "application/pdf"


def test_unlisted_types_have_no_inline_type():
    """The route falls back to attachment rather than rendering these."""
    for n in ("a.cbz", "a.zip", "a.py", "a.csv", "a.md"):
        assert F.content_type_for(Path(n)) is None, n


def test_every_previewable_type_has_an_inline_type():
    """Otherwise a file passes is_previewable and then can't be served."""
    for ext in F.PREVIEWABLE:
        assert F.content_type_for(Path("x" + ext)) is not None, ext


# ── url shape ──────────────────────────────────────────────────────────────

def test_preview_and_download_urls_differ():
    assert F.preview_url("tok") != F.public_url("tok")
    assert F.preview_url("tok").endswith("/p/tok")
    assert F.public_url("tok").endswith("/dl/tok")


def test_preview_returns_none_for_non_visual():
    assert F.preview(_mk("manga.cbz")) is None


def test_preview_returns_a_url_for_a_page():
    url = F.preview(_mk("index.html"))
    assert url and "/p/" in url


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
