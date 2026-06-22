---
name: pr-description
description: write a clear, reviewer-friendly pull-request description from a branch's changes
---

# Writing a pull-request description

Output ready-to-paste markdown with these sections:

## Summary
2–4 sentences: what this PR does and why it exists. Lead with the user-
or system-visible effect, not the implementation.

## Changes
Bulleted list of the concrete changes, grouped if there are many. Each
bullet is a single change a reviewer can verify.

## Testing
How it was verified — commands run, tests added, manual checks. If
something wasn't tested, say so honestly.

## Risk / Notes
Anything a reviewer should watch: migrations, config/env changes,
breaking changes, follow-ups deliberately left out.

Rules:
- Be specific and honest; never claim tests passed that weren't run.
- Keep it skimmable — a reviewer should grasp the PR in 30 seconds.
- No filler ("This PR aims to…"); state the change directly.
