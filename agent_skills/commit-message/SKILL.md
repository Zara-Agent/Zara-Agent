---
name: commit-message
description: write a clean Conventional Commits message from a diff or change description
---

# Writing a commit message

Follow the Conventional Commits format. Produce ONLY the message, ready to paste.

1. **Subject line**: `<type>(<scope>): <summary>`
   - `type` ∈ feat, fix, docs, style, refactor, perf, test, build, chore.
   - `scope` is the area touched (e.g. `auth`, `cron`, `gateway`) — optional.
   - `summary` is imperative, lower-case, no trailing period, ≤ 72 chars
     ("add retry", not "added retries").
2. **Body** (blank line after subject): WHY the change was made and any
   non-obvious context. Wrap at ~72 cols. Bullet multiple points. Omit if
   the subject fully covers it.
3. **Footer**: `BREAKING CHANGE:` notes and issue refs (`Closes #123`).

Rules:
- Describe what the change does, not a play-by-play of edits.
- One logical change per commit; if the diff does two things, say so and
  suggest splitting.
- Never invent a type/scope that doesn't match the actual diff.
