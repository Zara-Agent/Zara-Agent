# 🌟 ZARA NEXT-GEN ROADMAP 🌟
> [!NOTE]
> This roadmap documents the high-impact architectural upgrades, premium features, and voice synthesis additions designed to take Zara to the level of a fully autonomous cinematic AI assistant (Friday/Jarvis).

---

## 🧭 Architecture Overview

```mermaid
graph TD
    A[User / Telegram / PWA] -->|Voice/Text| B(Zara Bot Core)
    B -->|Autonomous Tool Loop| C{Tools Engine}
    C -->|Images| D[Stable Diffusion - Pollinations]
    C -->|Context| E[ZCC Python CCR Cache]
    C -->|Shell| F[Termux Native Subprocess]
    
    %% Proposed Upgrades
    B -.->|1. custom voice cloning| G[Edge-TTS / ElevenLabs]
    B -.->|2. semantic query| H[SQLite-Vec semantic memory]
    A -.->|3. telemetry data| I[PWA cyberpunk dashboard]
    B -.->|4. automated scheduler| J[Tech Hub news distiller]
    A -.->|5. automation triggers| K[iCloud shortcuts bridge]
```

---

## 📋 1. Vocal Synthesis Upgrade (Voice-to-Voice)
### 🎙️ Objective
Equip Zara with dynamically modulated voice cloning to mimic premium, cinema-grade virtual assistants.

### 🛠️ Key Specs
- **Dynamic Cadence Control**: Parse `[TONE]` markers (e.g. `[TONE: calm]`, `[TONE: dry]`, `[TONE: excited]`) directly from LLM outputs and adjust speech rate, pitch, and voice models accordingly.
- **Edge-TTS / ElevenLabs Integration**: 
  - Standard fallback: custom edge-tts synthesis presets inside `utils.py` mapped to a cinematic English voice.
  - Premium overlay: an ElevenLabs API wrapper supporting highly detailed custom-cloned voice styles.
- **Micro-animations**: Integrate voice note waves in the PWA interface showing active processing.

---

## 🎛️ 2. Cyberpunk PWA Command Center (UI/UX)
### 🎨 Objective
Transform the basic web panel into a premium, state-of-the-art cyberpunk interface.

### 🛠️ Key Specs
- **Glassmorphism Design**: Implementing modern Frosted Glass (`backdrop-filter`) visual styles, dark modes, and harmonious HSL color systems.
- **Real-Time Telemetry**:
  - Direct dashboard polling of your Termux phone's battery level, CPU utilization, active RAM usage, and uptime.
- **Thinking Pane Terminal**: A beautiful live-streaming log terminal showing Zara’s active reasoning outputs and tool logs.
- **Generated Canvas Gallery**: A visual layout containing all generated Stable Diffusion artworks with quick-sharing and metadata tags.

---

## 📰 3. Tech Hub Distiller (Autonomous News)
### 🤖 Objective
A daily background crawler sub-agent that acts as your personal technological researcher.

### 🛠️ Key Specs
- **Automated Scheduler**: Wakes up at your chosen hour (e.g. 08:30 AM) using the bot's scheduling loops.
- **Resource Scrapers**: Scrapes GitHub Trending repositories, HackerNews top posts, and your custom RSS/newsletter links.
- **Clean Synthesis**: Uses Zara’s compression engine to filter out sponsored articles or redundant announcements, creating a high-signal newsletter summary delivered directly to your Telegram DM.

---

## 🧠 4. SQLite-Vec Semantic Memory (Vector Database)
### 🧬 Objective
Upgrade Hindsight Memory from simple substring lookups to full semantic search.

### 🛠️ Key Specs
- **Vector Embeddings**: Introduce a lightweight vector database (like `sqlite-vec` or `numpy` semantic indexing) directly on the Termux phone.
- **Deep Association**: Allow memory recall based on meaning. If you ask *"who did we talk to about coding patterns?"*, Zara will associate the question with past interactions about developers even if the word "coding" wasn't explicitly saved in the fact.

---

## 📱 5. Deep iOS & iCloud Shortcut Integration
### 🔌 Objective
Bridge Zara with your Apple ecosystem triggers.

### 🛠️ Key Specs
- **Telemetry Triggers**: Use the `/api/push/send` endpoints of `zara_server.py` to push notification payloads directly to your iPhone.
- **Shortcut Actions**: Create Siri Shortcuts that run silently when your iPhone triggers a focus mode, location boundary (e.g. entering the office), or hits low battery—prompting Zara to proactively text or check in on you.

---

## 🌀 6. Dynamic Sensory & Attention Drift Autonomy
### 🧠 Objective
Move beyond mechanical, predictable schedules (cron jobs) to create an organic, unpredictable, and event-driven sense of agent initiative.

### 🛠️ Key Specs
- **Event-Driven Telemetry triggers ("Senses")**:
  - Automatically wake Zara's reasoning engine in the background when specific environmental shifts occur (e.g. your battery crosses a critical drop threshold, a file in your coding workspace is saved, or weather reports indicate a severe change).
- **Stochastic Sleep Cycles ("Attention Drift")**:
  - Instead of standard fixed timers, Zara uses a random probability distribution (e.g. Gaussian or Poisson) to calculate her next "attention window" length after completing any task.
  - This guarantees her proactive pings and system evaluations occur spontaneously and naturally across the day rather than at rigid, mechanical hour boundaries.

---

## 📚 7. Memory Layer (Stage 5)
### 🧠 Objective
Give Zara a long-form, file-backed, GitHub-archived memory that survives reboots, replays past context, and never touches the tunnel.

### 🛠️ Architecture
- **Per-day markdown** at `~/.memory/YYYY-MM-DD.md` indexed by a small local SQLite (`index.sqlite`).
- **PII guard** (`memory_layer/pii.py`): scans every write for email/phone/names; whitelists `owner` and `GUEST_NAME`. Length-preserving redact so layout/line numbers don't shift.
- **Write gate** (`memory_layer/write_gate.py`): every clean turn is written immediately; dirty turns ask `yes`/`no` for a redacted write, agent doesn't stall.
- **Recall** (`memory_layer/recall.py`): grep + LLM-rank, injected into every reply's system prompt as `## Relevant past conversations`; never breaks the reply path (exceptions are swallowed).
- **Archive** (`memory_layer/archive.py`): every idle cycle, push the day's `.md` + `index.sqlite` to a private `owner/zara-memory` repo via a PAT in `~/.agent_env`. Local files are pruned after a successful push.
- **Idle cron** (`cron/memory_jobs.py`): runs every 6h, archives when 24h-stale, debounced 48h TG nudge on failure, quiet hours 23-08.
- **Pre-commit hook** (`.git/hooks/pre-commit`): blocks commits that contain PII; audit log at `agent_commits.jsonl`.
- **Diagnostics**: `/memory` and `/memory_recall <query>` TG commands surface status.

### 🚦 Rollout Checklist
1. **All 119 tests green**:
   ```
   python tests/test_pii.py             # 30
   python tests/test_store.py           # 18
   python tests/test_recall.py          # 14
   python tests/test_write_gate.py      # 12
   python tests/test_archive.py         #  7
   python tests/test_memory_idle.py     # 12
   python tests/test_migrate.py         # 10
   python tests/test_handlers_memory.py # 14
   python tests/test_e2e_memory.py      #  2
   ```
2. **Sandbox the PAT**: in a temp `~/.agent_env`, set `GITHUB_MEMORY_TOKEN=<test PAT>` and `GITHUB_MEMORY_REPO=owner/zara-memory` (or a test repo).  Verify `memory_layer.archive.archive_to_github` works against a real `git clone`.
3. **Install the pre-commit hooks**:
   ```
   bash scripts/install_memory_hooks.sh --with-archive
   ```
4. **Day 1**: ship with `Store()` but `prune_after_push=False`.  Local writes happen, recall works, no push yet.  Watch for 24h.
5. **Day 2**: flip `prune_after_push=True`.  Watch the archive repo on GitHub.
6. **Day 3**: wire the idle cron (Phase 8).  Verify the TG nudge fires only when expected (48h debounce + quiet hours).
7. **Day 7+**: wire v1 path (Phase 13).  Both v1 and v2 write to markdown.  Defer — Phase 13 is intentionally held back ~1 week from Phase 6 to keep blast radius small.

### 🛟 Backout
The memory layer is **additive** — it never replaces either of the existing SQLite stores (`memory.py`, `hindsight.py`).
```
rm -rf .memory/
git revert <memory-layer commit>
```
The archive repo is independent and stays.  v1 (`main_v1.py`) is untouched and works without any of this.

### 🧪 v1 path wiring (deferred)
Currently only the v2 gateway writes to `Store()`.  The v1 path (`agent.py`'s `process_image_text` / `process_text_only`) does not.  To wire it, add a `memory_store: Store` kwarg on `ZaraAgent.__init__` and enqueue a `store.append_turn` (with `WriteGate` for PII approval) after each assistant reply — fire-and-forget, `threading.Thread(daemon=True)` matching the existing pattern in `memory.py:184-186`.  Tests in `tests/test_v1_writes_to_markdown.py`.  **Hold this back ~1 week from Phase 6 to confirm v2 stability first.**

---
> [!TIP]
> Each of these proposals is designed to be fully modular and can be implemented incrementally to ensure maximum device stability and seamless deployments.
