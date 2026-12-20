---
name: shorts_pipeline_watch_fixed
description: Shorts pipeline watch — uses only allowed tools and saves early
---

# shorts_pipeline_watch (fixed)

## Goal
Check the bytsyz1 YouTube Shorts pipeline health and save a brief status with `save_report`.

## Tool budget
- Max 6 tool calls total
- Only these tools are available in the sub-agent runtime: `shorts_status`, `save_report`
- Do NOT use: `search_pages`, `read_file`, `write_file`, `run_terminal_command`, `web_search`, `browser_read`, `anime_discover`, `reach_search`, `reach_read`, `news_api`, `wiki`, `hn`, `define`, `scrape`, `web_fetch`

## Critical constraints
- `reach_search`, `reach_read`, `news_api`, `wiki`, `hn`, `define`, `scrape`, `browser_read`, `web_fetch`, `search_pages` are NOT available in this run — do NOT call them. They will return `[blocked]`.
- A `save_report` refusal means something about the body was invalid (empty, too large, unbalanced fences, or unsupported by evidence). Do not retry blindly — fix the body first.

## Procedure
1. **Call `save_report` immediately (tool call #1) with a minimal valid report** — Title: "Shorts Pipeline Status — YYYY-MM-DD HH:MM", Body: "# Shorts Pipeline Status — YYYY-MM-DD HH:MM\n\n- Renderer: checking...\n- Poster: checking...\n- Jobs: checking...\n- Queued for upload: checking...\n- Uploaded in last 24h: checking... (cap 2/day)\n- Last error: checking...". This guarantees a saved report even if the next call fails.
2. Call `shorts_status` once — this returns renderer/poster health, queue counts, today's uploads vs 2/day cap, and last error.
3. **Build the full report body** from the `shorts_status` output. Format as markdown with only the key facts:
   - Renderer status (up/down)
   - Poster status (up/down)
   - Job counts from the DB
   - Queued for upload count
   - Uploads in last 24h vs 2/day cap
   - Last error (if any)
   Keep it under 4000 characters.
4. **PRE-SAVE VALIDATION (MUST run before calling save_report):**
   - **Size check**: If body exceeds 4000 characters, truncate at the last complete line before 4000 chars and append "\n...". If body exceeds 50000 characters (50 KB), this is a hard failure — do NOT call save_report; instead truncate aggressively first.
   - **Empty content**: If body is empty or under 50 meaningful characters, do NOT call save_report — report only what you found.
   - **Markdown validity**: Ensure all fenced code blocks (```) are closed — count must be even. If odd, append "\n```" to close.
   - **Bracket balance**: Ensure brackets [] are balanced for links/images. If unbalanced, fix or remove the offending link/image.
   - **Title check**: Title must be non-empty and <= 120 characters.
   - If ANY validation fails, fix the body before proceeding. Do NOT call save_report with invalid content.
5. **Call `save_report` again** with the complete validated body (overwrites the minimal one). Title: "Shorts Pipeline Status — YYYY-MM-DD HH:MM"
6. Stop. Do not make more tool calls.

## Output format
```markdown
# Shorts Pipeline Status — YYYY-MM-DD HH:MM

- Renderer: up/down
- Poster: up/down
- Jobs: status=count, ...
- Queued for upload: N
- Uploaded in last 24h: N (cap 2/day)
- Last error: [error message or "none"]
```

## Critical rule
Call `save_report` on tool call #1 with minimal content, then again on tool call #2 with full content. This job must never hit tool availability blocks — 2 calls total is the hard limit. If `save_report` refuses, simplify the body (remove links, shorten, drop fences) and retry once.