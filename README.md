# Agent Modules — File Structure

Split from the original monolithic `agent.py`.

```
agent_modules/
├── main.py            ← Entry point. Run this.
├── config.py          ← All env vars and constants
├── security.py        ← SingleInstance lock, sanitize_command, is_path_safe, validate_evolved_code
├── memory.py          ← ConversationMemory (SQLite: messages, facts, summaries, reactions)
├── hindsight.py       ← HindsightMemory (long-term: retain, recall, reflect)
├── evolver.py         ← GeneticEvolver (self-modifying code evolution)
├── web_utils.py       ← web_fetch, web_search, HTML→Markdown, Ollama summariser
├── system_prompt.py   ← build_system_prompt() with Zara mode overlay + German tutor section
├── stickers.py        ← StickerCache (lazy-load Telegram sticker packs)
├── utils.py           ← strip_actions, send_email, TimerManager, VoiceHandler
├── agent.py           ← AndroidAgent: tool definitions, native execution, process_message
├── handlers.py        ← All Telethon event handlers and /commands
├── proactive.py       ← ProactiveMessenger (random check-ins) + ChannelMonitor (@PythonHub)
├── german_tutor.py    ← GermanTutor (daily tip scheduler, 5 rotating categories)
├── webhook.py         ← aiohttp server: /morning/iphone, /sleep, /wakeup, /ubuntu/register
│
├── subagent_base.py   ← ★ NEW: BaseSubAgent class, registry, SubAgentRunner
├── filesystem_agent.py← ★ NEW: File browser, Python code runner, file sender
├── job_agent.py       ← ★ NEW: LinkedIn/Indeed/Naukri/Glassdoor scraper + resume generator
└── gmail_agent.py     ← ★ NEW: Gmail IMAP reader + AI digest/summary
```

## How to run

```bash
cd agent_modules
python main.py
```

## New commands

### Sub-agents
| Command | Description |
|---------|-------------|
| `/agent <name> <task>` | Run any sub-agent directly |
| `/agent job_hunter find Python jobs in Mumbai` | Job search |
| `/agent gmail check unread emails` | Gmail check |
| `/agent filesystem run python code to list files` | Filesystem ops |

### Job hunting
| Command | Description |
|---------|-------------|
| `/jobs <role> [location]` | Search all portals (LinkedIn, Indeed, Naukri, Glassdoor) |
| `/jobs Python developer Mumbai resume` | Search + generate tailored resume |
| `/jobs AI engineer remote all` | Search + resume + cover letter |
| `/jobprofile` | View your job search profile |
| `/jobprofile set title Senior Python Developer` | Update profile field |
| `/jobprofile set skills Python, FastAPI, Docker, AI` | Update skills list |

### Gmail
| Command | Description |
|---------|-------------|
| `/gmail` | Smart summary of inbox (last 7 days) |
| `/gmail unread` | Unread emails only |
| `/gmail search naukri` | Search for keyword |
| `/gmail from notifications@linkedin.com` | Filter by sender |

### Filesystem & code
| Command | Description |
|---------|-------------|
| `/run <python code>` | Execute Python directly |
| `/sendfile /sdcard/Download/report.pdf` | Send any device file to chat |
| `/filetree [path] [depth]` | Browse directory tree |

### Natural language (through main agent)
These work as natural conversation too:
- "run this code: `print('hello')`"
- "find Python developer jobs in Pune and generate a resume"
- "check my emails and tell me if anything is urgent"
- "send me the file at ~/report.pdf"
- "show me what's in ~/projects"
- "zip the ~/myapp folder and send it"

## New environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| GMAIL_EMAIL | `owner@mail.test` | Gmail address |
| GMAIL_APP_PASSWORD | — | Gmail app password (required for Gmail sub-agent) |

### Setting up Gmail app password
1. Go to https://myaccount.google.com/security
2. Enable 2-Step Verification (required)
3. Go to https://myaccount.google.com/apppasswords
4. Create an app password for "Mail"
5. Set `GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx` in your environment

## Job profile

On first run, a default profile is created at `~/.agent_data/job_profile.json`.
Edit it directly or via `/jobprofile set <field> <value>`.

Fields: `name`, `title`, `experience`, `skills`, `education`, `location`,
`email`, `phone`, `linkedin`, `github`, `summary`, `target_roles`,
`target_locs`, `salary_range`, `work_type`

## Sub-agent architecture

```
SubAgentRunner.run("job_hunter", task, context, chat_id)
       │
       ▼
BaseSubAgent.run_task()
  - uses self._llm() / self._llm_async() for Ollama calls
  - uses self.send_to_telegram() for streaming updates
  - uses self.send_file_to_telegram() for file delivery
       │
       ▼
SubAgentResult { status, output, files, data }
```

To add a new sub-agent:
```python
# myagent.py
from subagent_base import BaseSubAgent, SubAgentResult, register

class MyAgent(BaseSubAgent):
    name = "my_agent"
    description = "Does something cool"
    system_prompt = "You are..."

    async def run_task(self, task, context, chat_id) -> SubAgentResult:
        result = await self._llm_async([...])
        return SubAgentResult(output=result)

register(MyAgent())
```

Then `import myagent` in `main.py` — done.

## Dependencies

```
pip install telethon aiohttp requests
# Optional:
pip install vosk          # offline speech-to-text
```
