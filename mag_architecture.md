# MAG Architecture for Zara

---

## 1. Basic MAG (Current / Minimum Viable)

### Core Components
| Component | Implementation | Purpose |
|---|---|---|
| Episodic Fact Store | SQLite FTS5 (explicit_facts table) | Persistent, queryable facts about Owner (weight, anime watched, preferences, corrections) |
| Semantic Memory | SQLite-vec (vector embeddings) | Fuzzy recall - what anime did Owner like? -> nearest neighbors |
| Bootstrap Context (Hot Layer) | Markdown files (identity.md, user.md, explicit.md, projects.md, tools.md, cronjobs.md, history.md, chats.md) | Pre-loaded every turn - identity, user profile, explicit facts, project status, tool conventions, cron jobs, life history, chat patterns |
| Conversation Buffer | Last N turns (configurable, ~20-30) | Immediate context, recent intent |
| Retrieval Router | recall_facts (explicit) + recall_markdown (semantic) | Two-path lookup: exact fact match vs. fuzzy semantic search |
| Write Path | save_fact (explicit) + update_memory_file (bootstrap) + auto-extraction from chat | Durable writes - explicit facts, bootstrap updates, periodic summarization |

### Data Flow (Per Turn)
User Input
    |
    v
[Bootstrap Loader] -> injects 8 markdown files into system prompt (CAG layer)
    |
    v
[Recall Engine] -> recall_facts(query) + recall_markdown(query)
    |           |
    |           +-> Explicit facts (FTS5) - exact, high-confidence
    |           +-> Semantic chunks (vec) - fuzzy, broader coverage
    v
[Context Assembly] -> Bootstrap + Recalled Facts + Recent Turns + User Input
    |
    v
[LLM Generation]
    |
    v
[Auto-Extraction] -> New facts detected? -> save_fact / update_memory_file

### Strengths
- Zero external deps (SQLite only)
- Sub-100ms recall
- Human-readable bootstrap (editable, auditable)
- Explicit facts = ground truth, never hallucinated

### Limits
- No temporal reasoning (what did Owner say last Tuesday?)
- No cross-session episode linking
- Vector search = semantic only, no structured query
- Bootstrap grows unbounded - no auto-pruning

---

## 2. Advanced MAG (Target Architecture)

### New Components
| Component | Tech | Purpose |
|---|---|---|
| Episodic Memory Graph | Neo4j / Kuzu (embedded) | Nodes: events, entities, topics. Edges: temporal, causal, thematic. Enables what led to X?, timeline of project Y |
| Temporal Index | TimescaleDB / SQLite + time partitioning | Time-range queries, decay-weighted recall, recent vs historical |
| Hierarchical Summarization | LLM-driven (nightly cron) | Day -> Week -> Month -> Year summaries. Compresses history, preserves signal |
| Working Memory Scratchpad | In-turn key-value store | Multi-step reasoning, tool results, intermediate state - survives across tool calls in one turn |
| Memory Consolidation Agent | Nightly dreaming cron (Sia/reasoner) | Detects patterns, resolves contradictions, promotes important episodes to bootstrap |
| Contradiction Detector | LLM + rule-based | Flags two different values for one fact - asks for resolution |
| Importance Scoring | Learned / heuristic | Decay function: recency x frequency x emotional weight x explicit markup |
| Selective Forgetting | Policy-driven | Auto-archive low-importance, high-age episodes; retain bootstrap + high-score |
| Multi-Modal Memory | Vec + CLIP embeddings | Images, screenshots, voice transcripts indexed alongside text |
| Proactive Retrieval | Anticipatory fetch | Pre-load likely-needed context before user asks (e.g., morning briefing prep) |

### Advanced Data Flow
[Input] -> [Router: Explicit / Semantic / Temporal / Graph]
                |
                +-> Explicit Facts (FTS5) - instant, exact
                +-> Semantic Vec - fuzzy, topical
                +-> Temporal Index - time-bounded, decayed
                +-> Episodic Graph - relational, causal, narrative
                      |
                      v
[Fusion Layer] -> Re-ranks & merges results (cross-encoder / LLM judge)
                      |
                      v
[Context Budget Allocator] -> Fits into token budget:
    - Bootstrap (fixed, ~8k tokens)
    - High-importance recalled (dynamic, ~4k)
    - Recent turns (fixed, ~4k)
    - Working scratchpad (dynamic, ~2k)
                      |
                      v
[LLM Generation + Tool Use]
                      |
                      v
[Consolidation Queue] -> New episodes -> Graph + Vec + Temporal + Importance score
                      |
                      v
[Nightly Dreaming] -> Summarize, detect contradictions, promote, prune

### Advanced Capabilities Unlocked
| Capability | Basic | Advanced |
|---|---|---|
| What did we discuss about the rover project last month? | No | Yes (temporal + graph) |
| Show me the timeline of Owner's weight changes | No | Yes (temporal index) |
| Why did Owner reject that job match? | No | Yes (causal graph) |
| Remind me of the anime recommendation I liked | Partial | Yes (importance + graph) |
| Summarize my last 3 months of progress | No | Yes (hierarchical summaries) |
| Proactive: You haven't mentioned the rover in 2 weeks | No | Yes (proactive retrieval) |
| Auto-resolve: You said one value, earlier another | No | Yes (contradiction detector) |

### Migration Path (Incremental)
1. Add Temporal Index - partition explicit_facts by month, add valid_from/valid_to
2. Nightly Summarization - extend dreaming cron to write daily/weekly summaries to history.md
3. Episodic Graph - start with Kuzu (embedded, no server); nodes = facts + chat episodes
4. Importance Scoring - heuristic: recency * 0.4 + explicit_mark * 0.3 + frequency * 0.2 + emotion * 0.1
5. Working Scratchpad - in-turn KV (Redis / SQLite temp table)
6. Contradiction Detection - LLM pass on new facts vs. existing
7. Proactive Retrieval - pre-fetch for scheduled briefings
8. Selective Forgetting - archive policy: score < threshold & age > 90 days -> cold storage

---

## 3. Zara-Specific Integration Points

| Existing System | MAG Hook |
|---|---|
| recall_facts | -> Explicit Fact Store (unchanged) |
| recall_markdown | -> Semantic Vec (unchanged) |
| save_fact | -> Write to Explicit + Graph + Temporal + Vec (fan-out) |
| update_memory_file | -> Bootstrap update + Graph node update |
| dreaming cron (5m) | -> Consolidation Agent (promote to Advanced) |
| memory_idle cron (6h) | -> Hierarchical Summarization |
| sentinel_reconcile (3m) | -> File change -> Episodic Graph node |
| Morning briefing | -> Proactive Retrieval consumer |
| Zara-Craft game state | -> Multi-Modal Memory (world state + screenshots) |

---

## 4. Schema Sketches

### Explicit Fact (Enhanced)
CREATE TABLE explicit_facts (
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT DEFAULT 'agent',
  confidence REAL DEFAULT 1.0,
  importance REAL DEFAULT 0.5,
  valid_from TIMESTAMP,
  valid_to TIMESTAMP,
  superseded_by INTEGER,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

### Episodic Graph (Kuzu)
CREATE NODE TABLE Episode (
  id INT64, timestamp TIMESTAMP, summary STRING, importance DOUBLE
);
CREATE NODE TABLE Entity (
  id INT64, name STRING, type STRING
);
CREATE REL TABLE MENTIONS (FROM Episode TO Entity);
CREATE REL TABLE TEMPORAL (FROM Episode TO Episode, relation STRING);
CREATE REL TABLE THEMATIC (FROM Episode TO Episode, topic STRING);

---

## 5. Decision: Build Order

Phase 1 (Week 1-2): Temporal index + Nightly summarization + Importance scoring
Phase 2 (Week 3-4): Kuzu graph + Contradiction detector + Working scratchpad
Phase 3 (Month 2): Hierarchical summaries + Proactive retrieval + Selective forgetting
Phase 4 (Ongoing): Multi-modal (images/voice) + Learned importance + Cross-session reasoning

---

Generated for Owner - Zara's MAG architecture reference
Basic = what runs today. Advanced = where we're going. Hybrid = both coexist.