"""memory_layer — file-backed long-form memory for Zara.

Source of truth: one markdown file per day under ``.memory/YYYY-MM-DD.md``.
Indexed by a small local SQLite (``index.sqlite``) so the recall path can
return ranked matches in under a second.

Layers (kept thin and independent):

  pii         — pre-write PII scan/redact, no LLM
  format      — render a turn block to markdown
  paths       — on-disk + index + audit paths
  store       — append_turn, read_day, iter_days, keyword_search, grep
  bootstrap   — structured bootstrap files (identity, user, explicit, etc.)
  recall      — extract keywords, rank via local ollama, prompt block
  recall_prompt — shared prompt-block renderer
  write_gate  — pause+ask flow when PII blocks a write
  auth        — load PAT/repo from ``~/.agent_env`` (never log the PAT)
  archive     — push ``.memory/`` to ``owner/zara-memory`` via the PAT
  audit       — commit audit log (one JSONL row per pre-commit check)
  migrate     — cold-start seed from ``ConversationMemory``/``HindsightMemory``

The import shape:

    from memory_layer.store import Store
    from memory_layer.pii import scan, redact
    from memory_layer.format import render_turn_block

The ``Store`` constructor is the only thing the gateway needs to know
about. Everything else is a private implementation detail of the
write/recall flows.

Nothing here depends on the tunnel. The only external service used is the
local ollama (for ranking candidates) and the GitHub archive repo.
"""
