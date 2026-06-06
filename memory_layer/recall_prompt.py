"""memory_layer/recall_prompt.py — placeholder for shared prompt-block
rendering.

Right now ``render_prompt_block`` lives in ``recall.py``. If the
gateway wants to render the same block in another context (e.g. the
``recall_markdown`` long-tail skill in Phase 9), it'll re-import from
``recall``. We keep this module as a stable import path so future
refactors don't break the gateway.
"""
from .recall import render_prompt_block  # noqa: F401
