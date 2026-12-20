---
name: daily_defense_brief_fixed
description: Daily defence brief for CDS/SSB prep — uses only allowed tools and saves early
---

# daily_defense_brief (fixed)

## Goal
Produce a concise daily defence brief for CDS/SSB preparation and save it with `save_report`.

## Tool budget
- Max 10 tool calls total
- Only these tools are available in the sub-agent runtime: `news_api`, `wiki`, `hn`, `reach_search` (web only), `reach_read` (web only), `save_report`
- Do NOT use: `search_pages`, `read_file`, `write_file`, `run_terminal_command`, `web_search`, `browser_read`, `anime_discover`, `define`, `scrape`, `web_fetch`

## Critical constraints
- `define`, `scrape`, `browser_read`, `web_fetch`, `search_pages` are NOT available in this run — do NOT call them. They will return `[blocked]`.
- A `save_report` refusal means something about the body was invalid (empty, too large, unbalanced fences, or unsupported by evidence). Do not retry blindly — fix the body first.

## Procedure
1. **Call `save_report` immediately (tool call #1) with a minimal valid report** — Title: "Daily Defence Brief — YYYY-MM-DD", Body: "# Daily Defence Brief — YYYY-MM-DD\n\n## Top Headlines\n- Fetching...\n\n## Tech / Defence Tech\n- Fetching...\n\n## Key Terms\n- Fetching...\n\n## Gaps\n- Initial save — updating with live data". This guarantees a saved report even if later calls fail.
2. Call `news_api` with category=general, country=in, limit=5 for top India headlines.
3. Call `news_api` with category=technology, country=in, limit=3 for tech relevant to defence.
4. Call `hn` with query="defence" OR "military" OR "DRDO" OR "ISRO", limit=3.
5. Call `wiki` for any major defence term in headlines (e.g., "Agni missile", "INS Vikrant", "DRDO") — max 2 calls.
6. **Build the full report body in a variable.** Format as markdown with sections:
   - **Top Headlines** (from news_api)
   - **Tech / Defence Tech** (from news_api tech + HN)
   - **Key Terms** (from wiki)
   - **Gap note** if any source failed
7. **Before each tool call after step 1, check accumulated content length** — if it exceeds 3000 characters, STOP gathering and go to step 8.
8. **PRE-SAVE VALIDATION (MUST run before calling save_report):**
   - **Size check**: If body exceeds 4000 characters, truncate at the last complete line before 4000 chars and append "\n...". If body exceeds 50000 characters (50 KB), this is a hard failure — do NOT call save_report; instead truncate aggressively first.
   - **Empty content**: If body is empty or under 50 meaningful characters, do NOT call save_report — report only what you found (even "no new defence news today").
   - **Markdown validity**: Ensure all fenced code blocks (```) are closed — count must be even. If odd, append "\n```" to close.
   - **Bracket balance**: Ensure brackets [] are balanced for links/images. If unbalanced, fix or remove the offending link/image.
   - **Title check**: Title must be non-empty and <= 120 characters.
   - If ANY validation fails, fix the body before proceeding. Do NOT call save_report with invalid content.
9. **Call `save_report` again** with the complete validated body (overwrites the minimal one). Title: "Daily Defence Brief — YYYY-MM-DD"
10. Stop. Do not make more tool calls after save_report.

## Output format
```markdown
# Daily Defence Brief — YYYY-MM-DD

## Top Headlines
- [headline](url) — source

## Tech / Defence Tech
- [headline](url) — source

## Key Terms
- **Term** — one-line explanation

## Gaps
- [source] failed: [reason]
```

## Critical rule
Call `save_report` on tool call #1 with minimal content, then again by tool call #8 at latest with full content. A short saved report beats a long unsaved one. If any external API call fails, continue with what you have — do not retry failed calls. If `save_report` refuses, simplify the body (remove links, shorten, drop fences) and retry once.