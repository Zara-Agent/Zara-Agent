#!/bin/bash
# scripts/install_memory_hooks.sh — install the PII pre-commit hook
# in both the main repo and the memory archive clone.
#
# Run on the Termux box (where the gateway runs and where the archive
# clone lives).  Idempotent — safe to re-run.
#
# Usage:
#   bash scripts/install_memory_hooks.sh                 # main repo only
#   bash scripts/install_memory_hooks.sh --with-archive  # main + archive clone
#
# The hook is the small bash script at memory_layer/hooks/pre-commit.
# It runs `memory_layer.pii.scan` over the staged content and blocks
# the commit (exit 1) if PII is found.

set -e

REPO_DIR="${HOME}/files"
ARCHIVE_DIR_DEFAULT="${HOME}/zara_memory"

# parse args
WITH_ARCHIVE=0
for arg in "$@"; do
  case "$arg" in
    --with-archive) WITH_ARCHIVE=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

install_one() {
  local target_dir="$1"
  local label="$2"
  if [ ! -d "$target_dir/.git" ]; then
    echo "skip $label: $target_dir is not a git repo"
    return 0
  fi
  mkdir -p "$target_dir/.git/hooks"
  cp "$REPO_DIR/memory_layer/hooks/pre-commit" "$target_dir/.git/hooks/pre-commit"
  chmod +x "$target_dir/.git/hooks/pre-commit"
  echo "  installed pre-commit hook in $label ($target_dir)"
}

echo "installing memory layer pre-commit hooks…"
install_one "$REPO_DIR" "main repo"
if [ "$WITH_ARCHIVE" = "1" ]; then
  if [ -d "$ARCHIVE_DIR_DEFAULT" ]; then
    install_one "$ARCHIVE_DIR_DEFAULT" "archive clone"
  else
    echo "  archive clone not found at $ARCHIVE_DIR_DEFAULT — skipping"
    echo "  (run with --with-archive once archive has been cloned at least once)"
  fi
fi

echo "done.  verify with: cd $REPO_DIR && git commit --allow-empty -m 'test' 2>&1 | head -3"
