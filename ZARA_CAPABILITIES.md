# Zara — Capabilities, Integrations & Roadmap

_Last updated: 2026-06-09. Living doc — what Zara can do, what's wired,
and what's left._

---

## 1. Third-party integrations

### ✅ Live & credential-configured
| Integration | What it does | How it's reached | Creds |
|---|---|---|---|
| **Telegram** (40+ tools) | send/edit/delete messages, files, photos, albums, reactions, polls, locations, contacts; create/join/leave groups & channels, members, admins, invite links, titles | always-on gateway tools | session ✓ |
| **Notion** | search / read / create / append pages | **v2 gateway skills** (`notion_search/read/create/append`) | `NOTION_TOKEN` ✓ |
| **Gmail** | read, search, summarise, unread digests, draft replies | `gmail` sub-agent | `GMAIL_APP_PASSWORD` ✓ |
| **Web search + fetch** | web_search, web_fetch, perplexity_search, page→markdown summarise | `utils/web_utils` + `researcher` agent | — |
| **Vision** | describe / answer about images (multimodal) | Ollama `images` field (verified) | — |
| **Voice** | STT in (vosk) + TTS out (edge-tts, natural Aria voice). STT accuracy limited by the *small* vosk model — upgrade to vosk-model-en-us-0.22 for much better hearing (needs ~1.8GB download). | gateway voice handler | local model ✓ |
| **OCR** | text extraction from images | OCR.space API | — |
| **YouTube** | download video (≤720p) / audio (mp3) + send to chat; fetch transcript to summarise a video without downloading | `youtube_download`, `youtube_transcript` (v2 gateway) | yt-dlp ✓ |
| **PDF** | extract text from PDFs | `extract_pdf_text` | — |

### 🟡 Wired but needs setup / unverified
| Integration | Status / gap |
|---|---|
| **GitHub** | `integrationmaster` agent exists, but `GITHUB_TOKEN` is **empty** → set a token in `~/.agent_env` to use it |
| **WhatsApp** | `integrationmaster` agent — present, not verified |
| **Job boards** (LinkedIn / Indeed / Naukri / Glassdoor) | `job_hunter` agent — web-scrape based |
| **Browser automation** | `job_applier` agent — auto-fills job applications |

### 🧠 Specialist sub-agents (delegate via `run_agent`)
- `coder` — coding specialist on **kimi-k2.5:cloud** (reads/edits/writes + runs/tests code in a sandbox)
- `reasoner` — hard-thinking on **glm-4.6:cloud** (read-only analysis/planning)
- `researcher` — deep web research → markdown report
- `gmail` — Gmail read/summarise/draft
- `job_hunter` / `job_applier` — find + auto-apply to jobs
- `filesystem` — browse/run files
- `integrationmaster` — WhatsApp + GitHub

---

## 2. Core capabilities (this session's build-out)

- **Multi-model agentic core** — Zara (gemma4:31b) orchestrates; routes
  coding → coder (kimi), hard reasoning → reasoner (glm), research →
  researcher. Universal tool-call parser handles any model format.
- **Sandboxed code execution** — coder can run/test code (allowlist, no
  shell, cwd-locked to ~/files, secrets scrubbed). Gated git commit via
  `ZARA_EXEC_ALLOW_GIT_WRITE=1`.
- **Self-evolution** — Zara can write + hot-load her own new tools
  (`create_skill`, security-screened).
- **Unified cron** — 8 background jobs (proactive pings, telemetry,
  dreaming, routines, german tutor, memory idle, user reminders).
- **User reminders** — recurring (`@every 15m`, cron) + one-time
  (`@in 30m`, `@at 17:00`) + snooze, all from chat.
- **Memory** — per-day markdown + fts5 + bootstrap "learns Owner" files;
  PII auto-redacted silently (email/phone only).
- **Group chats** — replies in groups when @mentioned/replied.
- **Sparring persona** — "let's debate" flips her into opponent mode.

---

## 3. What's left — "can do" vs "have to do"

### 🔴 Have to do (broken / needs you)
- **PWA dashboard** — public URL is down. The Cloudflare tunnel `agent`
  was deleted; needs a new `zara` tunnel → `example.com` → :8090.
  Commands are ready; the harness won't let the agent run cloudflared
  DNS/tunnel commands, so **you paste them** (2 steps). Dashboard itself
  is healthy on :8090.
- **GitHub token** — `integrationmaster` / coder-push need a
  `GITHUB_TOKEN` in `~/.agent_env`. Until then GitHub is dead.
- **Rotate the GitHub PAT** — flagged in the security audit (may have
  been exposed). Rotate + re-store.

### 🟡 Should verify (likely works, untested on phone)
- Vision on a real photo you send (verified via API, not via Telegram).
- Voice note round-trip (STT→reply→TTS) end to end.
- Notion + Gmail end-to-end from a chat command.
- send_photo / send_reaction (stage 1e leftovers).

### 🟢 Can do (nice upgrades, optional)
- **Vision into the gateway** — photos currently handled on the v1 path;
  move into v2 so the image arrives with full conversation context.
- **PR creation for the coder** — needs GitHub token + a push path
  (deliberately disabled now for safety).
- **A "fast" sub-agent** on a tiny model for quick lookups.
- **Calendar / Google Drive / Sheets** integrations (not wired yet).
- **Spotify / home automation** (not wired).
- **Clean up stale root-level duplicate modules** (deploy hygiene).
- **Push the bootstrap-memory repo to GitHub** (phase 23, pending).

---

## 4. Operational notes
- Live model: `gemma4:31b-cloud`. Coding: `kimi-k2.5:cloud`. Reasoning:
  `glm-4.6:cloud`. (qwen3-coder:480b-cloud 500s on agentic payloads.)
- Restart: `nohup bash scripts/restart_v2.sh > ~/agent_v2.log 2>&1 & disown`
  (must be bash; kill via `pgrep -f '[p]ython3 -u main_v2'`).
- Flags: `ZARA_CRON_PRIMARY=1` (cron on, in ~/.agent_env),
  `ZARA_GROUP_CHATS=1`, `ZARA_PII_MODE=redact`,
  `ZARA_EXEC_ALLOW_GIT_WRITE` / `_ALLOW_INSTALL` (off).
