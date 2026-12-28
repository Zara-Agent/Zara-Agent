<div align="center">

# 🌙 Zara

**A personal AI agent that lives in your chats.**<br>
Telegram · Discord · tools · memory · a crew of sub-agents · guarded autonomy

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-bot-26A5E4?logo=telegram&logoColor=white)
![Discord](https://img.shields.io/badge/Discord-multi--bot-5865F2?logo=discord&logoColor=white)
![Runs on](https://img.shields.io/badge/runs%20on-Raspberry%20Pi%205-C51A4A?logo=raspberrypi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
[![tests](https://github.com/Zara-Agent/Zara-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Zara-Agent/Zara-Agent/actions/workflows/tests.yml)

[What she does](#-what-she-does) · [The crew](#-the-crew) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [Config](#-configuration) · [Projects](#-the-zara-family) · [Security](#-security--privacy)

</div>

---

**🎬 [Watch the 3-minute intro: Zara introduces herself](docs/media/zara_intro.mp4)** (her script types itself out as she speaks). The film is generated from code in [zara-intro-video](https://github.com/Zara-Agent/zara-intro-video).

Zara talks to you on **Telegram** and **Discord**, remembers what matters, uses real tools, hands bigger jobs to specialist sub-agents and can keep working on her own. She is built to run 24/7 on a small always-on box such as a Raspberry Pi 5, with the language model served by a local [Ollama](https://ollama.com) or by [NVIDIA NIM](https://build.nvidia.com) through a small compatibility shim.

She ships with **258 tools and 5 SKILL.md workflows**, listed in [docs/SKILLS.md](docs/SKILLS.md). The numbers come from `scripts/count_skills.py`, which builds the real tool registry.

> A personal project shared as-is: no hosted service and no support promise. Read [Security & privacy](#-security--privacy) before you connect real accounts.

## ✨ What she does

| | |
|---|---|
| 💬 **Chats everywhere** | One gateway serves Telegram and Discord. Each persona can have her own Discord bot; in a private DM only the persona you are talking to answers. |
| 🧠 **Memory that stays tidy** | A day-by-day markdown store with recall at answer time, session summaries, a PII write gate, fact correction and a deleted-facts list so removed things stay removed. |
| 🛠️ **Real tools** | Telegram actions, web search and page fetch, PDF and OCR, YouTube download and transcripts, Notion, Gmail digests, GitHub, calendar, price watches, anime and manga alerts. |
| ⏰ **Reminders and briefings** | Natural-language reminders (Hinglish too) and a daily morning briefing. |
| 🎙️ **Voice** | Speech in with Vosk, speech out with edge-tts or Kokoro. |
| 🤝 **Sub-agent team** | `coder`, `reasoner`, `researcher`, `gmail`, `filesystem`, `job_hunter`, `job_applier`, `ml_intern`, `integrationmaster` and more, with delegation briefs, timeouts and per-agent workspaces. |
| 🤖 **Guarded autonomy** | A scheduled tick lets her pick up tasks, run allow-listed commands and sub-agents, then report back. Cooldown, command allow-list and a "no fake done" receipt check. |
| 🩺 **Self-checks** | Honesty and coder evals, a silent-failure watchdog, a CI self-heal script and a log of tool receipts. |
| 💼 **Job pipeline** | Ingest, de-duplicate and score postings, build tailored résumés (LaTeX → PDF) and feed a shortlist to the briefing. |

## 👯 The crew

Zara is the main voice. The others are separate characters, each with her own voice, memory notes and Discord account.

| Persona | Vibe |
|---|---|
| **Zara** | Warm, soft Hinglish. The orchestrator. |
| **Zoya** | Curious nerdy researcher; asks real follow-ups. |
| **Myra** | Polished, confident recruiter with a teasing edge. |
| **Sia** | Calm and deadpan; few words, dry humour. |
| **Nova** | Bubbly geeky ML intern; caps, emoji, tech references. |
| **Rhea** | Chaotic, sassy coder; slang, code jokes, comebacks. |

Say `/zoya`, `/myra`, `/sia`, `/nova` or `/rhea` to talk to one of them, `/all` for a group chat with everyone, and `/zara` to go back. Each girl keeps her own notes; these chats stay out of Zara's memory.

## 🧩 How it works

```mermaid
flowchart LR
    T[Telegram] --> G
    D[Discord] --> G
    W[Web / CLI] --> G
    G[gateway<br/>sessions · personas · modes] --> L[agent loop]
    L --> TO[tools]
    L --> A[sub-agents]
    L --> M[(memory layer)]
    L --> C[core<br/>autonomy · safe_exec · briefing]
    L -->|OLLAMA_URL| S[nim_shim.py]
    S -->|chat| N[NVIDIA NIM]
    S -->|embeddings · health| O[local Ollama]
```

- **`gateway/`** is the orchestrator: sessions, persona and mode overlays, the turn loop, tool dispatch and a local fallback when the cloud model is down.
- **`nim_shim.py`** speaks the Ollama protocol, sends **chat** to NVIDIA NIM with failover both ways and proxies everything else to real Ollama. See [docs/NIM_RUNBOOK.md](docs/NIM_RUNBOOK.md).
- **`main_v2.py`** is the Telegram entry point; **`discord_bot.py`** runs every Discord bot in one process.

<details>
<summary><b>Repository layout</b></summary>

| Path | What lives there |
|---|---|
| `main_v2.py`, `discord_bot.py`, `nim_shim.py` | Entry points: Telegram, Discord, the NIM shim |
| `zara_server.py`, `zara_server_app/` | PWA dashboard: entry point, and its routes, pages, auth and push code |
| `discord_app/`, `telegram_app/` | Helpers behind the Discord and Telegram entry points |
| `gateway/` | Orchestrator, sessions, personas, turn loop |
| `agents/` | Sub-agents and their shared base class |
| `core/` | Config, autonomy, briefing, `safe_exec`, résumé and job pipeline |
| `tools/` | Tool implementations |
| `memory_layer/` | Memory store, recall, PII gate, corrections, consolidation |
| `cron/`, `scripts/` | Scheduled jobs, start scripts, evals, CI self-heal |
| `protocol/`, `orchestrator/` | Message schema and validation; blackboard and state store |
| `zara-healer/`, `aiaudit/` | Self-healing loop and a small Go audit module |
| `agent_skills/` | Folder-based `SKILL.md` instruction packs |
| `deploy/`, `docs/`, `tests/` | systemd examples, subsystem docs, test suite |

</details>

## 🚀 Quick start

You need **Python 3.11+**, a **Telegram account** for her to run as, and a language model: a reachable Ollama, an `NVIDIA_API_KEY` for NIM, or both.

`main_v2.py` logs in as a Telegram **user account** through Telethon, not with a bot token. Login needs all three of `TELETHON_API_ID`, `TELETHON_API_HASH` (from [my.telegram.org](https://my.telegram.org)) and `TELETHON_SESSION`. Once the dependencies are installed, this asks for the ID and hash, signs you in and prints the session string (treat it like a password):

```bash
python -c 'from telethon.sync import TelegramClient; from telethon.sessions import StringSession
with TelegramClient(StringSession(), int(input("API ID: ")), input("API hash: ")) as c: print(c.session.save())'
```

**The easy way.** One command makes the virtualenv, installs the dependencies and opens a guided setup screen that writes your `.env` for you (secrets are typed hidden and the file is saved `chmod 600`):

```bash
git clone https://github.com/Zara-Agent/Zara-Agent.git
cd Zara-Agent
./install.sh
```

<details>
<summary><b>What the setup screen looks like</b></summary>

```text
╭──────────────────────────────────────────────────────────╮
│                                                          │
│                         Z A R A                          │
│                personal AI agent · setup                 │
│                                                          │
╰──────────────────────────────────────────────────────────╯

  Step 1/5  Checking your machine
  ✓ Python 3.13.5
  ✓ dependencies installed

  Step 2/5  Telegram account
  API ID:
  API hash (hidden):
  Session string (hidden):
  Bot token (hidden) (Enter to skip):
  Your chat ID:

  Step 3/5  Language model
  1) Local Ollama            2) NVIDIA NIM (through nim_shim.py)
  Choose [1]:

  Step 4/5  Optional extras (press Enter to skip any)
  Add Discord bots? [y/N]:
  Add integrations (Notion, Gmail, GitHub, Brave search)? [y/N]:

  Step 5/5  Where she keeps her memory
  State folder [./.agent_data]:

  Write .env now? [Y/n]:
  ✓ wrote .env (permissions 600)
```

Re-check an existing install any time with `python scripts/setup_wizard.py --check`.

</details>

**By hand**, if you prefer:

```bash
git clone https://github.com/Zara-Agent/Zara-Agent.git
cd Zara-Agent

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # fill in TELETHON_API_ID, TELETHON_API_HASH,
                              # TELETHON_SESSION and ALLOWED_CHAT_IDS at least
set -a; source .env; set +a

python main_v2.py             # Telegram
```

Message her account from a chat whose ID is in `ALLOWED_CHAT_IDS` (find yours with [@userinfobot](https://t.me/userinfobot)). Other private chats are ignored.

In groups she answers only when mentioned or replied to. With `ALLOWED_GROUP_IDS` empty, the sender must also be in `ALLOWED_CHAT_IDS`; in a group listed there, anyone can get a reply, and unlisted groups are ignored. `ZARA_GROUP_CHATS=0` turns group replies off.

<details>
<summary><b>Use NVIDIA NIM instead of local Ollama</b></summary>

```bash
export NVIDIA_API_KEY=...                        # from build.nvidia.com
python nim_shim.py &                             # listens on :11435
export OLLAMA_URL=http://localhost:11435/api/chat
python main_v2.py
```

</details>

<details>
<summary><b>Add Discord</b></summary>

Set `DISCORD_TOKEN_ZARA` (plus any persona tokens such as `DISCORD_TOKEN_MYRA`), `DISCORD_OWNER_ID` and `DISCORD_CHAT_ID`, then run `python discord_bot.py`.

</details>

For a long-running install, run `main_v2.py`, `discord_bot.py` and `nim_shim.py` as systemd services (`deploy/` has a unit-and-timer example) and keep the env file readable only by that user. A few scripts in `scripts/` assume the author's layout, so adjust their paths.

## ⚙️ Configuration

Everything comes from environment variables (see `core/config.py` and [`.env.example`](.env.example)).

| Variable | Purpose |
|---|---|
| `TELETHON_API_ID`, `TELETHON_API_HASH`, `TELETHON_SESSION` | Telegram user-account login (all required) |
| `AGENT_TOKEN` | Optional bot token for timer notifications; not used to log in |
| `ALLOWED_CHAT_IDS` | JSON list of chat IDs allowed to talk to her, e.g. `[123456789]` |
| `ALLOWED_GROUP_IDS`, `ZARA_GROUP_CHATS` | Groups where anyone who mentions her gets a reply (JSON list), and the group switch (default on) |
| `OLLAMA_URL`, `OLLAMA_MODEL` | Chat endpoint and model (point `OLLAMA_URL` at the shim to use NIM) |
| `NVIDIA_API_KEY`, `NIM_*` | Key and routing/breaker settings for `nim_shim.py` |
| `AGENT_DATA_DIR`, `AGENT_MEMORY_DIR` | Where state and the memory store live |
| `DISCORD_TOKEN_<NAME>`, `DISCORD_OWNER_ID`, `DISCORD_CHAT_ID` | Discord bots and the owner |
| `NOTION_TOKEN`, `GMAIL_EMAIL`, `GMAIL_APP_PASSWORD`, `GITHUB_TOKEN`, `BRAVE_API_KEY`, `OCR_API_KEY` | Integrations |
| `ZARA_AUTONOMY`, `ZARA_AUTONOMY_COOLDOWN_H` | Autonomy switch and cooldown |
| `ZARA_SESSION_GAP_HOURS` | Silence after which a new session starts (default 4) |
| `ZARA_EXEC_ALLOW_GIT_WRITE`, `ZARA_EXEC_ALLOW_INSTALL` | Let the sandboxed coder commit or install (off by default) |

Never commit a real `.env`; it is in `.gitignore`.

## 🧪 Tests

```bash
pip install -r requirements-ci.txt
python scripts/ci_tests.py          # every test file, each in a throwaway environment
pytest tests/test_pii.py            # or a single file
```

CI runs the same commands on Python 3.13, in four shards, plus a compile check. Run the suite **file by file**: one `pytest tests/` run can hang part-way because some files leave state behind. Files that need the live internet are listed with the reason in [tests/ci_excluded.txt](tests/ci_excluded.txt). After adding or changing a tool, run `python scripts/count_skills.py --write`.

## 📚 Docs

Start at [docs/README.md](docs/README.md): [gateway](docs/gateway.md) · [agents](docs/agents.md) · [memory layer](docs/memory-layer.md) · [autonomy](docs/autonomy.md) · [watchdog](docs/watchdog.md) · [voice](docs/voice-pipeline.md) · [briefing](docs/briefing.md) · [reminders](docs/reminders.md) · [job pipeline](docs/job-pipeline.md) · [NIM runbook](docs/NIM_RUNBOOK.md). `ZARA_CAPABILITIES.md` lists what is wired.

## 🌐 The Zara family

| Repo | What it is |
|---|---|
| **[Zara-Agent](https://github.com/Zara-Agent/Zara-Agent)** | The brain: gateway, agents, memory, Telegram and Discord (this repo) |
| **[Zara-Desktop](https://github.com/Zara-Agent/Zara-Desktop)** | Linux desktop companion: glowing orb, voice, screen awareness, desktop skills |
| **[Zara-Code](https://github.com/Zara-Agent/Zara-Code)** | Local-first terminal coding agent (Ink TUI plus a Python engine) |
| **[zara-os](https://github.com/Zara-Agent/zara-os)** | React PWA front end for Zara |
| **[Zara-Craft](https://github.com/Zara-Agent/Zara-Craft)** | A small browser voxel game with Zara as your companion |
| **[Zara-Watchdog](https://github.com/Zara-Agent/Zara-Watchdog)** | Off-box uptime monitor on GitHub Actions that alerts you on Telegram |

## 🔒 Security & privacy

- **Owner-only by default.** She answers only senders in `ALLOWED_CHAT_IDS` and the Discord owner; groups listed in `ALLOWED_GROUP_IDS` are open to their members. Treat the session string and any bot token like passwords; if one leaks, revoke it (Telegram Settings > Devices, or BotFather).
- **Narrow shell.** `core/safe_exec.py` runs an allow-list of commands without a shell, locks the working directory, scrubs secrets from the environment and blocks risky forms like `find -exec`. Git writes and installs stay off unless you enable them.
- **Gated memory.** The PII write gate stops sensitive data from being stored by accident; removed facts go on a deleted list.
- **Opt-in autonomy.** Rate-limited; read [docs/autonomy.md](docs/autonomy.md) before turning it on.
- This public copy had personal data, tokens, chat logs and memory databases removed. If you spot something that should not be here, please open an issue.

## 📄 License

[MIT](LICENSE)
