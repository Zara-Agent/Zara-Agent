# Zara on NVIDIA NIM — runbook

Deployed 2026-08-16. Zara's chat path runs on NVIDIA NIM through a local
Ollama-protocol shim, with bidirectional failover to Ollama.

## Why a shim and not a new client class

`core.config.OLLAMA_URL` is dereferenced in **156 places**, and not all of
them are chat — callers rewrite it into `/api/tags` (health probes),
`/api/generate` (memory consolidation) and `/api/embed` (semantic index).
Patching every call site to speak OpenAI would be a huge diff with a
near-certain missed path, and a missed path here does not crash — it
quietly keeps talking to the old backend. One seam beats 156.

## Shape

```
Zara ──> OLLAMA_URL=http://localhost:11435/api/chat ──> nim_shim (:11435)
                                                          │
                          POST /api/chat ────────────────►│──> NIM  (OpenAI-compat)
                          everything else ───────────────►│──> Ollama (:11434)
```

Embeddings, `/api/tags` and `/api/generate` never touch NIM.

Routing is by model name alone: a name containing `/` goes to NIM
(`nvidia/nemotron-…`), anything else goes to Ollama (`kimi-k2.7-code:cloud`).
So a role moves between backends by changing its env var — no code change.

## Roles

| Role | Primary | Failover |
|---|---|---|
| Orchestrator (`OLLAMA_MODEL`) | `nvidia/nemotron-3-super-120b-a12b` | `gemma4:31b-cloud` |
| Reasoning (`REASONING_MODEL`) | `nvidia/nemotron-3-ultra-550b-a55b` | `gpt-oss:120b-cloud` |
| Vision (`VISION_MODEL`) | `nvidia/nemotron-nano-12b-v2-vl` | `gemma4:31b-cloud` |
| Coding (`CODING_MODEL`) | `kimi-k2.7-code:cloud` (Ollama) | `nvidia/nemotron-3-super-120b-a12b` |
| Evolution | `glm-5.2:cloud` (Ollama) | `nvidia/nemotron-3-ultra-550b-a55b` |

Failover is bidirectional for every role. `qwen3:0.6b` is deliberately
excluded — it is the local degraded model, and routing its fallback over
the network defeats the reason it exists.

## Files

- `nim_shim.py` — the shim
- `tests/test_nim_shim.py` — 28 tests (translation + failover)
- `/etc/systemd/system/zara-nim-shim.service`
- `.agent_env` — NIM block at the end, overrides earlier exports

## Rollback

Fastest (shim stays up, stops using NIM):

    NIM_SHIM_PASSTHROUGH=1 in .agent_env; systemctl restart zara-nim-shim

Full revert (bypass the shim entirely):

    # in .agent_env, delete from the "NVIDIA NIM" banner to EOF
    sudo systemctl restart zara-telegram zara-server zara-discord
    sudo systemctl disable --now zara-nim-shim

Backups: `.agent_env.bak-nim-20260816`, `.agent_env.bak-precutover-20260816`.

Disable failover only (a dead primary becomes an error):

    NIM_FAILOVER=0

## Verified 2026-08-16

- 28/28 unit tests on the Pi venv
- context clean to **51,789 prompt tokens** (needle at head recovered) — the
  `num_ctx` fix does not apply to NIM, context is server-side
- Hermes tool calls **4/5** on the real 154-skill prompt, both nemotrons;
  the miss ("what time is it") was an honest "I don't have a clock tool",
  not a fabrication
- full loop with real tool execution: `list_skills` ran, returned the true
  154/59/95, reported accurately
- **live failover both ways**: NIM refused → tried Ollama; Ollama 401 →
  served from NIM in 411ms

## Gotchas

**`think:false` is load-bearing.** The shim translates it into
`chat_template_kwargs:{"thinking":false}`. Without it the nemotrons emit raw
chain-of-thought directly into `content` with **no `<think>` tags to strip**
("The user asks: ... So we must output"), which reaches Telegram and poisons
the Hermes parser.

**NIM's `/v1/models` is a catalogue, not an entitlement list.** It advertises
models that 404 for this account. Re-probe before adding any model:

| Model | Status |
|---|---|
| `moonshotai/kimi-k2.6` | 404 not entitled |
| `openai/gpt-oss-120b` | timeout |
| `deepseek-ai/deepseek-v4-flash-0731` | timeout |
| `mistralai/codestral-22b-instruct-v0.1` | 404 not entitled |
| `qwen/qwen3-next-80b-a3b-instruct` | 410 EOL 2026-07-27 |
| `z-ai/glm-5.2` | works but ~59s — unusable in chat |
| `nvidia/llama-3.3-nemotron-super-49b-v1.5` | works but ~42s |

**Ollama cloud was 401 Unauthorized at cutover** (device-auth drop — all
cloud models, local ones fine). Until `ollama signin` is re-run, the Ollama
half of every pair is dead and everything is being carried by NIM. Check:

    curl -s http://localhost:11434/api/chat \
      -d '{"model":"gemma4:31b-cloud","messages":[{"role":"user","content":"hi"}],"stream":false}'

## Not yet verified

Her **voice on real history**. The full-loop test used a throwaway chat_id,
so no history was rehydrated and the reply came out more neutral than her
usual register. Voice is emergent from rehydrated history, not the prompt,
so only a real Telegram message from Owner confirms it.
