# Sub-agent team & self-built skills

For heavy work, Zara doesn't do it inline — she hands it to a specialist
sub-agent, or builds a new tool for herself.

## The team

Each canonical agent has a pet name Zara uses when reporting
(`agents/subagent_base.py`):

| Call it | Pet name | Does |
|---|---|---|
| `coder` | **Rhea** | writes + runs code, files, system ops |
| `reasoner` | **Sia** | hard analysis + planning |
| `researcher` | **Zoya** | deep web research |
| `recruiter` | **Myra** | resumes / hiring / screening |
| `ml_intern` | **Nova** | training / fine-tuning scripts |

(Other agents exist too — gmail, job, hiring, german_tutor, etc. — but these
five are the everyday team.)

## Delegating — the `run_agent` tool

Zara orchestrates; the agents do the heavy lifting. The rule (from the system
prompt):

- **Delegate ONLY when it's genuinely heavy or multi-step**: actually writing/
  running/debugging code, building a feature, real file/system work, deep
  multi-source research, training, or screening a resume. For those, call
  `run_agent` in the first turn.
- **Answer simple things herself.** A quick question, a short opinion, "what do
  you think" — do NOT delegate. Routing everything to Rhea is wrong.
- **Be honest about status**: say "Rhea's on it, result incoming ⏳" and never
  claim done before the agent's result actually arrives.

Sub-agents can delegate to each other too (the `delegate` skill), capped at
**2 hops** so it can't loop. Proven live (Sia → Rhea fixed a job_pipeline bug).

## Self-built skills — `tools/tool_engine.py`

If Owner asks for something Zara can't yet do, she **builds** it instead of
punting:

- `build_skill` — codegen (on a strong model, glm) writes the tool, RUN-tests
  it, auto-fixes failures, and saves it to her persistent skill library.
- `call_tool` — runs a saved skill; self-heals a crashed skill and retries.
- Every generated skill passes a **strict code firewall** before it can run.
  Skills are plain Python (json, math, re, urllib, Path…) — **no imports, no
  shell, no secret/file access.**

For bigger jobs she delegates to Rhea (`run_agent('coder')`) instead.

## Gotchas

- Report in Zara's voice, not raw plumbing — the pet-name map turns
  "✅ coder done (saved to …)" into "Rhea's got it". See `pet_name()` in
  `agents/subagent_base.py`.
- The 2-hop delegation cap is a loop guard; don't raise it casually.
- Generated skills are sandboxed on purpose. If a skill "can't read a file",
  that's the firewall, not a bug — the work belongs in a real agent instead.
