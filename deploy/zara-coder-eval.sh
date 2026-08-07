#!/bin/bash
# Row 11 launcher: source the runtime env (CODING_MODEL, OLLAMA_URL, WEBHOOK_*)
# then run the continuous coder eval. Mirrors zara-run.sh's sourcing order so
# the eval sees exactly what the live bot sees.
set -a
source /opt/zara/.agent_env
set +a
cd /opt/zara
exec /opt/zara/.venv/bin/python -u /opt/zara/scripts/coder_eval.py