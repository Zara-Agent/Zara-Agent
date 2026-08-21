# Recall ranking eval

The instrument behind the fusion retune in `docs/mag_architecture.md`.
Read-only: it never writes to the store and never touches a service.

## Why this exists

The fusion stage was switched off on a number (-11.7 points of recall@5)
and switched back on with a different one (+12.5 on paraphrase queries,
p=0.002). Neither number was available from reading the code, and the
first three attempts to produce them were wrong in ways that still printed
a plausible table. This harness is what is left after those failures.

## Running it

Everything runs against the LIVE store, so source the env first:

    cd /opt/zara-data/eval_recall
    set -a && source /opt/zara/.agent_env && set +a
    export OLLAMA_URL="http://localhost:11434/api/chat"

    python known_item.py       # lexical shape: query built from the target
    python exploratory.py      # adjacent + paraphrase shapes
    python decide.py           # both shapes, all configs, McNemar
    python sem_diag.py         # why is the vector arm empty?
    python embed_latency.py    # what timeout does the embed actually need?

`decide.py` pickles candidate sets to `c_*.pkl`, so re-runs are instant and
every config is scored against byte-identical candidates. Delete the pickles
after changing anything that affects candidate GENERATION (the keyword
search, the filter, min_cos, the timeout); keep them when only changing
RANKING.

## The four traps

Each of these produced a believable result before it was caught.

**1. Sample the whole store, not half of it.**
`sorted(store.iter_days(descending=True))` re-sorts ASCENDING. The first
version then took `days[::step][:26]` and covered only the oldest half, so
the two most recent age buckets were empty and recency was being judged on
data where it could only lose. Caught by an empty column in the output.
This is why results are broken out by target age.

**2. Change one variable per probe.**
The first explanation of the empty vector arm relaxed the timeout AND
`min_cos` in the same call, then blamed `min_cos`. Isolated properly
(`sem_diag.py`) it was 100% timeout and 0% threshold. Those have opposite
fixes.

**3. Pin every config; inherit nothing.**
Rows labelled `k=60` originally read `fusion.py`'s constants. The moment
production was retuned those rows silently became `k=2` and the ladder
printed a baseline that no longer existed. `CONFIGS` now passes k,
recency_weight, lambda_ and diversify explicitly. Only `verify_replica()`
inherits, because its whole job is to match the real function.

**4. Caches make slow paths look free.**
`SemanticIndex` caches query embeddings per process. With both timeout arms
built in one process the 0.6s pass hit vectors the 1.5s pass had already
embedded, and the timeout appeared to cost nothing. Use
`EVAL_ONE_TIMEOUT=0.6` / `=15` and compare two separate runs.

## Two invariants the harness enforces on itself

**Ceiling.** Before scoring, it checks how often the target is in the
candidate pool at all. A ranker cannot retrieve what was never fetched, so
recall@5 is meaningless without it. A shape with a near-zero ceiling is
reported as UNMEASURABLE rather than as 0%. An early second shape built its
queries as contiguous slices of the source turn; `_filter_candidates` drops
those as self-echo, so it scored 0.0% for every config and meant nothing.

**Replica.** `rank_fusion()` re-implements `recall._fuse_arms` with the
constants exposed as parameters. It is asserted identical to the real
function on 40 real queries before any number is printed. An eval of a
paraphrase of the code under test is worthless.

## Interpreting the shapes

- `known-item` builds the query from the target's own keywords. Lexical by
  construction, so bm25 is expected to win and the semantic arm contributes
  ~nothing (83.5% -> 83.5%). That is not evidence semantic is useless; it is
  evidence this shape cannot see what semantic is for.
- `paraphrase` has a model reword the target. This is where fusion earns its
  place: 3.8% -> 15.0%.
- `adjacent` (query from an assistant reply, target the user turn it
  answered) is model-free but weak — top-1 is 0.0% for every config and the
  spread is inside noise at n=81. Kept for completeness, not relied on.

Because the two informative shapes pull in OPPOSITE directions, an
aggregate score across them would hide the finding. Report them separately.

## Significance

Comparisons are PAIRED — same queries, different ranker — so `decide.py`
uses an exact McNemar test. An unpaired proportion test would overstate the
evidence by ignoring that most queries fail under both configs. It matters
here: 15.0% vs 3.8% is 12 hits versus 3 out of 80, and the result rests on
10 gained / 0 lost, not on the percentages.
