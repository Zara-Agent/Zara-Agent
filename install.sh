#!/usr/bin/env bash
# One-step installer: virtualenv + dependencies, then the guided setup screen.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\033[1;36m==>\033[0m %s\n' "$1"; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || die "python3 not found. Install Python 3.11 or newer."
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || die "Python 3.11+ is required (found $($PY -V))."

if [ ! -d .venv ]; then
  say "Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

say "Installing dependencies (this can take a few minutes)"
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt || die "pip install failed. Some packages are optional; see requirements.txt."

say "Starting the setup screen"
exec python scripts/setup_wizard.py "$@"
