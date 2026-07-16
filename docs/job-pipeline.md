# Job pipeline

How job listings get into Zara and how the best ones reach the morning
briefing. Code: `core/job_pipeline.py`. Store: `DATA_DIR/jobs.db` (SQLite).

## Flow

1. **n8n** scrapes job boards on a schedule (RemoteOK, Remotive, HN, LinkedIn,
   and India boards via TinyFish — Naukri/Internshala/LinkedIn).
2. n8n POSTs the listings to `POST /jobs/ingest` (webhook, `X-Secret`).
3. `ingest()` dedupes, scores each against `job_profile.json`, and stores them.
4. The morning briefing picks the top-scored jobs and shows them.

## Dedup + the "invalid link" bug (fixed 2026-07-16)

Each row is keyed by an `id`. `ingest()` uses `j["id"]` if the scraper gives a
stable one, else falls back to the **URL**.

The LinkedIn scraper gives **no stable id**, so the full URL became the key —
and LinkedIn URLs carry tracking params that change every scrape:

```
.../jobs/view/ai-ml-junior-developer-at-bnp-paribas-4373914724
    ?position=17&pageNum=0&refId=...&trackingId=...
```

Two problems:

- **Broken dedup:** the params change, so the same job kept getting stored as
  "new" — 446 rows for only ~231 real jobs.
- **Invalid links:** the stored URL with its `+ = & ?` characters gets mangled
  when it's put into a chat message and clicked, so the job looked "invalid"
  (the posting itself was live).

Fix — `_canon_url()` strips the query string:

```python
def _canon_url(url):
    return url.split("?", 1)[0].split("#", 1)[0]
```

`ingest()` now dedupes on and stores the clean `/jobs/view/...-<id>` URL. Old
rows were backfilled and the store deduped to one row per canonical URL (kept
`shown` flags; relabeled url-shaped ids to the canonical URL so future scrapes
dedup against them). DB backups at `/tmp/jobs.db.bak*`.

## Scoring (see also the zara-job-sources notes)

`_score(job, profile)` matches on the **title only** (tags are seller-supplied
SEO spam — treat them as hostile), scores location on its own field (+3 for
India — a role he can take beats a better one he can't), penalises seniority
(fresher), and parses stated experience with `_min_years()`.

## Hard rule

**Never auto-apply.** The pipeline shortlists; Owner applies himself.

## Gotchas

- Don't key dedup on scraper-supplied volatile fields (URLs with tracking
  params, timestamps). Key on the stable job id or a canonicalised URL.
- Tags are spam. Anything that scores/filters on them gets gamed. Score the
  title.
- `jobs.db` table `jobs`: `id, title, company, url, location, source, tags,
  score, ts, shown, llm_score`. Open read-only (`mode=ro`) when inspecting —
  the live process writes to it.
