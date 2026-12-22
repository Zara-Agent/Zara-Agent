# MAG Architecture for Zara

Memory-Augmented Generation on Zara's stack: **bootstrap markdown (hot
context)** + **FTS5 keyword search** + **vector embeddings** + **structured
facts** + **episodic day files**.

> **Status convention.** Every section is tagged **LIVE** (running in
> production, with the evidence), **PARTIAL**, or **PROPOSED** (designed, not
> built). The first version of this document described the target state in
> the present tense, which cost a day of debugging: §6's fusion pipeline read
> as shipped when nothing implemented it, and §4's fact layer read as healthy
> while holding four rows. A design doc that cannot be distinguished from a
> status report is worse than no document.
>
> Last verified end-to-end on the Pi: **2026-08-18**.

---

## Layer map

| # | Layer | Status | Evidence (2026-08-18) |
|---|-------|--------|------------------------|
| 1 | Hot context (bootstrap `.md`) | **LIVE** | 8 files in `.memory/bootstrap/` |
| 2 | Keyword / FTS5 | **LIVE** | `index.sqlite` turns table plus FTS rows |
| 3 | Vector / semantic | **LIVE** | `vectors.sqlite`: 12,612 vectors, 100% coverage |
| 4 | Structured facts | **LIVE (thin)** | 3 rows — real, but barely populated |
| 5 | Episodic day files | **LIVE** | `.memory/YYYY-MM-DD.md`, FTS-indexed |
| 6 | Fusion & rerank | **LIVE** | `memory_layer/fusion.py`, 39 tests |
| 7 | Consolidation | **PARTIAL** | `memory_idle` cron runs; no re-embed step |
| 8 | Proactive injection | **LIVE** | autonomy cron + `add_intention` |
| 9 | Cross-session continuity | **LIVE** | files + sqlite survive restart; nightly git push |
| 10 | Write paths | **LIVE** | see table below |
| 11 | Read paths | **LIVE** | see table below |
| 12 | Governance & retention | **PARTIAL** | PII guard + fact decay live; no episodic TTL |

---

## 1. Hot context — **LIVE**

Injected into the system prompt every turn, no retrieval:
`identity.md`, `user.md`, `explicit.md`, `projects.md`, `tools.md`,
`cronjobs.md`, `history.md`, `chats.md`, plus recent turns and an
authoritative "now" line.

This is the **real** fact surface, not §4 — a point worth stating plainly,
because the layer named "facts" holds 3 rows while these files hold
everything that actually shapes her answers.

## 2. Keyword / FTS5 — **LIVE**

SQLite FTS5 over every stored turn. `Store.relevance_search` scores
`3·coverage − bm25 + recency`. Backs `recall_markdown` and the keyword arm
of §6.

Scope note: it indexes **turns only** — not tool outputs, not the bootstrap
files, not indexed documents. The earlier draft claimed all four.

## 3. Vector / semantic — **LIVE (since 2026-08-18)**

`nomic-embed-text` (768-dim) via local Ollama, L2-normalised float32 in
`vectors.sqlite`, keyed `(day, ts_iso, role)`.

This layer was **dark for the twenty days to 2026-08-18** and nothing
reported it:

- `nomic-embed-text` had been evicted from Ollama (last vector written
  `2026-07-29`), and `SemanticIndex.search` swallows every exception by
  design, so recall degraded to keyword-only in silence;
- `ZARA_SEMANTIC_MEMORY` also defaulted to **0**, so the arm was not wired
  into the live bot at all — the live log said
  `semantic memory disabled (keyword recall only)`.

The gate was set to 0 because the model was believed too slow. Re-measured
against the real 12.6k index, that diagnosis blamed the wrong half:

| step | before | after |
|------|--------|-------|
| embed (warm) | 68 ms | 68 ms |
| cosine scan | **866 ms** (pure-python dot loop) | **4-7 ms** (numpy matmul) |
| end-to-end `search()` | ~934 ms | **101-121 ms** |

The scan is a matrix-vector product; numpy does it ~200× faster and
bit-identically (worst delta 7e-08, float32 rounding). The matrix is cached
in memory and invalidated on write. Budget is 600 ms, so the gate now
defaults **on**; `ZARA_SEMANTIC_MEMORY=0` still disables it.

A numpy-free fallback (`_scan_python`) is kept and tested.

## 4. Structured facts — **LIVE, thin**

`facts` table in `zara_memory/memory.db`, written by `save_fact`, ranked by
`get_facts_ranked` (`3·coverage + recency`, 14-day half-life).

**It holds 3 rows.** Treat this layer as available, not as populated. A
fourth row — `schedule: "team meeting at 11 AM, dentist appointment at 4 PM"`
— was auto-extracted, never true as a *standing* fact, and was removed on
2026-08-18 (backup: `zara_memory/facts-backup-20260818.sql`). That single row
is the argument for keeping auto-extraction on a short leash: it is rendered
into every prompt, so one fabricated fact becomes a fabrication she repeats.

As of 2026-08-18 facts are rendered into the recall block under
`## Facts on file`, deliberately **separate** from recalled conversation: a
curated `location: City` is a different kind of claim from "something
Owner once said", and merging them invites quoting old chat as established
fact.

## 5. Episodic — **LIVE**

Per-day markdown (`.memory/YYYY-MM-DD.md`) is the source of truth; the sqlite
index points into it with `file:line` citations.

Note the `messages` table in `memory.db` holds only ~117 rows and is **not**
the episodic store; the day files plus `index.sqlite` are.

## 6. Fusion & rerank — **LIVE (new, 2026-08-18)**

`memory_layer/fusion.py`. Replaces the previous blend, which was one
hand-tuned constant in `recall._merge_semantic`:

```python
score += 2.5 * cos      # 2.5 chosen by eye against "roughly 0..4" bm25 scores
```

Arms score on incompatible scales — bm25 is unbounded and lower-is-better,
cosine is 0..1, fact relevance is a token count — so adding raw numbers lets
whichever arm has the widest numeric range win regardless of confidence, and
any drift in bm25 scaling silently re-weights the whole system.

```
        keyword (FTS5)   vector (cosine)   facts
              │                │             │
              └────────────────┼─────────────┘
                               ▼
                 1. Reciprocal Rank Fusion  (k=60)
                               ▼
                 2. Recency                 (half-life 30d)
                               ▼
                 3. MMR                     (λ=0.7)
                               ▼
                       top-K → prompt block
```

1. **RRF** — `Σ w/(k+rank)`. Ranks only, so arm scales cannot leak in and
   there is no constant to drift. `k=60` damps the head, so two arms
   *agreeing* beat one arm being loud.
2. **Recency** — multiplicative, `2^(-age/half_life)`. Default mode is
   **boost** (`1 + 2^(-age/H)`), not decay. Literal decay multiplies an old
   memory toward zero, so a perfect match from three months ago loses to a
   mediocre one from yesterday — the wrong failure for a bot whose value is
   long-horizon recall. `mode="decay"` implements the literal reading for A/B.
   (The earlier draft wrote `exp(-days/30)` while labelling the knob
   "half-life 30 days"; those are different numbers — `exp` gives a 20.8-day
   half-life. The code implements the label.)
3. **MMR** — `λ·rel − (1−λ)·max sim(d, selected)`, cosine when both items
   have vectors, token-Jaccard otherwise. Relevance is normalised by the
   **max**, not min-max: min-max pins the lowest candidate at exactly 0.0 so
   it can never be picked however novel it is, and stretches RRF's
   deliberately compressed range (1/61 vs 1/63) into a decisive one.

Pure and deterministic — no clock, no I/O, ages passed in — so it is fully
testable without Ollama, a store, or a network.

**Kill switch:** `ZARA_MAG_FUSION=0` restores the old blend.

Also fixed in the same pass: the junk filter (self-echo, canned deflections,
tool plumbing) now runs **before** ranking. It used to run after merging, so
garbage consumed candidate slots and could still be selected.

## 7. Consolidation — **PARTIAL**

`memory_idle` cron summarises old turns into `history.md`. The re-embed and
dedup steps described in the original draft are **not** implemented; new
summaries are not added to the vector index.

## 8. Proactive injection — **LIVE**

Autonomy cron reflects on unresolved threads and stale facts and writes
standing intentions via `add_intention`, surfaced next turn by
`read_intentions`.

## 9. Cross-session continuity — **LIVE**

Bootstrap files, `index.sqlite` and `vectors.sqlite` all persist; nightly
`memory_backup` pushes to a private GitHub repo; Discord shares the store.

## 10. Write paths — **LIVE**

| Trigger | Tool | Layer |
|---------|------|-------|
| Owner states a fact | `save_fact` | 4 |
| "remember this" | `update_memory_file` | 1 |
| Every turn | `Store.append_turn` (+ `on_append` embed) | 2, 3, 5 |
| Idle / nightly | `memory_idle` | 1, 5 |
| Document indexed | `index_document` | separate doc index |
| Self-reflection | `add_intention` | 1 |

## 11. Read paths — **LIVE**

| Need | Path | Measured |
|------|------|----------|
| Identity / active project | hot context | 0 ms |
| Fact lookup | `recall_facts` / `## Facts on file` | <10 ms |
| Keyword / phrase | `recall_markdown` (FTS5) | <50 ms |
| Conceptual | vector arm | ~110 ms |
| Fused recall (the default turn path) | §6 | **144-204 ms** |
| Document Q&A | `ask_documents` | ~500 ms |

## 12. Governance & retention — **PARTIAL**

- **LIVE** — PII guard scrubs writes and re-scans the rendered block;
  `mutation_history` audits bootstrap edits; `decay_facts` retires stale
  *auto* facts after 60 days and never touches `source='agent'|'manual'`.
- **NOT BUILT** — the "raw chat logs retained 90 days" TTL. Day files and
  turn vectors are kept forever. Deliberately left unbuilt: it deletes user
  data and nothing currently needs the space.

---

## Tuning knobs

Defined once in `memory_layer/fusion.py` and asserted against this table by
`tests/test_fusion.py`, so code and doc cannot drift.

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `RRF_K` | 2 | Sized for ~35 candidates. 60 (the TREC default) left rank 1 only 1.6% ahead of rank 2 |
| `MMR_LAMBDA` | 0.7 | Relevance stays in charge; breaks up near-duplicates |
| `RECENCY_HALF_LIFE_DAYS` | 30 | A real half-life, not an `exp` rate |
| `RECENCY_WEIGHT` | 0.2 | A tiebreak among comparably relevant memories. At 1.0 it outranked relevance outright |
| recency mode | `boost` | Never zeroes an old but perfect match |
| final limit | 5 | ~1.5k chars of prompt |
| vector top-k | 15 → fused | Over-fetch so MMR has room |
| facts in block | 3 | The table is thin; more would be padding |
| `min_cos` | 0.45 | Below this, cosine is noise. Measured 2026-08-21: 0 of 52 empty-arm cases were caused by this threshold |
| `ZARA_SEM_SEARCH_TIMEOUT` | 1.5 s | Captures 95% of query embeds. At 0.6 s the vector arm was silently absent on 21–57% of turns |

### Why `RRF_K` and `RECENCY_WEIGHT` were retuned (2026-08-21)

The first fusion release measured **−11.7 points of recall@5** against the
blend it replaced, and the cause was the interaction of two constants that
were each defensible alone.

RRF scores `1/(k + rank)`. With `k = 60` on the ~35 candidates recall
actually produces, rank 1 scores `1/61` and rank 2 scores `1/62` — a 1.6%
edge — and the *entire* 35-item ordering spans 1.557×. Recency in `boost`
mode multiplies by `1 + weight·2^(-age/half_life)`, so at `weight = 1.0` it
spanned 2.0× (1.705× across the store's real 76-day range).

Recency therefore had **more dynamic range than the whole relevance
ordering**: at `k = 60` the last item in a 35-candidate list could overtake
rank 1 on freshness alone, making the output effectively "sorted by age,
tie-broken by relevance."

Measured on the live store, candidate sets frozen so ranking is the only
variable (n=121 known-item, n=80 paraphrase):

| config | known-item | paraphrase |
|--------|-----------|------------|
| keyword only | 83.5% / .787 | 3.8% / .023 |
| `k=60, rec=1.0, +mmr` (first release) | 74.4% / .627 | 6.2% / .024 |
| `k=2, rec=0.2` (now) | 81.0% / .748 | **15.0% / .092** |

Paired exact McNemar on the same queries: the known-item difference is 2–3
queries and **not significant** (p = 0.25–0.50); the paraphrase gain is 10
gained / 0 lost, **p = 0.002**. `k` in [1, 5] measured within noise of each
other, so 2 is the middle of a plateau, not an optimum.

Two things this cost, recorded so they are not relearned:

- **A confidence gate was tried and removed.** It bypassed fusion when
  bm25's top hit led by a margin. It measured as a no-op on known-item
  recall (0 gained, 0 lost) and a *loss* on paraphrase (15.0% → 11.2%) —
  because on a paraphrase bm25 is confidently *wrong*, so gating on its
  confidence gates on the wrong signal.
- **Slot reservation was tried and not shipped.** Reserving one slot per
  arm gave identical recall on both shapes and only traded MRR between
  them (known +0.020, paraphrase −0.018). A wash, so the mechanism was not
  worth the complexity.

The harness lives in `/opt/zara-data/eval_recall/` (`known_item.py`,
`exploratory.py`, `decide.py`, `sem_diag.py`, `embed_latency.py`). It
caches candidate sets to disk, verifies its own replica against the real
`_fuse_arms` before reporting, and refuses to report a shape whose
*ceiling* — was the target retrievable at all? — is too low to measure.

Four ways the measurement lied before it told the truth, all of which
produced a plausible number:

1. **Sampling the wrong half.** `sorted(iter_days(descending=True))`
   re-sorts *ascending*, so the first stratified sample covered only the
   oldest half of the store. The two most recent age buckets were empty and
   recency was being judged on data where it could only lose. Caught by an
   empty column in the output, not by reading the code.
2. **Changing two variables in one probe.** The first attempt to explain
   the empty vector arm relaxed the timeout *and* the `min_cos` threshold
   together, then blamed the threshold. One variable at a time showed it
   was 100% timeout and 0% threshold — opposite fixes.
3. **A ladder inheriting production defaults.** Rows labelled `k=60` read
   `fusion.py`'s constants instead of pinning them, so the moment the
   defaults were retuned those rows silently became `k=2` and the ladder
   printed a baseline that no longer existed. Every config is now pinned.
4. **A cache making the slow path look free.** With both timeout arms built
   in one process, the 0.6 s pass hit query embeddings the 1.5 s pass had
   already cached, so the timeout appeared to cost nothing. The arms must
   run in separate processes.

A shape whose queries are substrings of their own source turns is also
unmeasurable — `_filter_candidates` drops them as self-echo, which is why
an earlier second shape scored 0.0% for every config and meant nothing.

## Verification

```
tests/test_fusion.py                39 passed   # RRF, recency, MMR, fuse()
tests/test_recall_fusion.py         20 passed   # wiring, filter order, facts, kill switch
tests/test_semantic_scan.py         12 passed   # numpy==python, cache invalidation
tests/test_guard_wrapper_and_self.py 15 passed  # (delegation guards, same pass)
```

## Known gaps

1. §7 consolidation does not re-embed its summaries.
2. §12 has no episodic TTL.
3. Facts are not embedded, so the vector arm cannot reach them; a fact only
   surfaces via token overlap or by being recent.
4. `recall._rank` / `_ollama_rank` are dead code — the LLM re-ranker is no
   longer called by any path.
5. `tests/test_e2e_memory.py::test_e2e_full_flow` fails (pre-existing,
   unrelated: it collects 0 entries and also trips a missing `daren` module).
