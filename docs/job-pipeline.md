# Job pipeline

How job listings get into Zara and how the best ones reach the morning
briefing. Code: `core/job_pipeline.py`. Store: `DATA_DIR/jobs.db` (SQLite).

## Flow

1. **n8n** scrapes job boards on a schedule (RemoteOK, Remotive, HN, LinkedIn,
   and India boards via TinyFish — Naukri/Internshala/LinkedIn), plus the
   global boards workflow below.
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

## Global boards workflow (added 2026-08-04)

`n8n/job-scan-global-boards.json` — import it in the n8n UI, then activate.
Two triggers: a 6-hourly schedule, and a Webhook on `/webhook/scan-jobs` so
Zara can fire it from chat with `n8n_run_workflow(name="Job Scan — Global
Boards")`. No Zara code change was needed — the n8n bridge skills already
exist in `tools/n8n_tools.py`.

It POSTs to `http://localhost:8080/jobs/ingest` with `X-Secret` read from
`{{ $env.WEBHOOK_SECRET }}` — the secret is **not** in the repo JSON.

### Which of the five boards actually work

Five boards were probed on 2026-08-04. Only one yields data server-side:

| Board | Probe | Status |
|---|---|---|
| **Built In** | 200, server-rendered, 25 jobs/page, stable numeric ids | ✅ **live** |
| SkipTheDrive | `/feed/` + `?feed=rss2` 302 → HTML, 0 `<item>`; listings JS-rendered | ❌ disabled node |
| Jobgether | no public API; `sitemap/index-offers.xml` empty (9 bytes) | ❌ disabled node |
| Wellfound | HTTP 403, Cloudflare bot block | ❌ disabled node |
| Underdog.io | `/jobs` is a marketing page, zero listings — closed network | ❌ disabled node |

The four dead ones are parked on the canvas as **disabled NoOp nodes** whose
`notes` record the blocker and what would unlock it (a headless-browser proxy
for three; nothing for Underdog — it's a profile-submit, sign up by hand).
They are deliberately visible rather than absent, and the scrape node emits
them in its `report` so a scan never *silently* contributes zero.

### Built In parsing

Cards are matched positionally, not by CSS class (classes churn, this doesn't):

- title + url + id — `<a href="/job/<slug>/<id>" data-id="job-card-title">`
- company — nearest `data-id="company-title"` **before** the title anchor
- location — first `fa-location-dot` span **after** the title anchor

`id` is stored as `builtin:<numeric id>`, so dedup works from the first run
(no URL-tracking-param problem like LinkedIn had).

Verified live: 59 unique jobs over 6 listing pages, **0 missing company, 0
missing location**; 35 clear the `min_score=3` briefing bar; entry-level roles
score 9–13 and senior/manager roles sink to −6.

**Caveat — Built In is a US board.** Most rows are US locations a fresher in
India can't take. Its `remote/entry-level` slice does return some India roles
(Kolkata, Gujarat) and `_score()` correctly gives those +3, but the India
inventory is thin and skews non-engineering. Treat Built In as a supplement to
the India boards, not a replacement.

### Live status

Imported and **active** on the Pi as workflow id `wpo7SLo9tE2OK6zL`.
First real run: 119 listings from 6/6 pages, 119 ingested. Second run:
116 dupes, 3 new — dedup confirmed working. 73 of the 119 clear `score>=3`.
Built In is now the second-largest source in `jobs.db` after linkedin.

### Gotcha: `localhost` vs `127.0.0.1` (cost us an ECONNREFUSED)

The ingest URL **must** be `http://127.0.0.1:8080/jobs/ingest`. The webhook
service listens on `0.0.0.0:8080` (IPv4 only), but Node 17+ resolves
`localhost` to IPv6 `::1` first — so n8n dials `[::1]:8080` and gets
`ECONNREFUSED`. `curl` prefers IPv4, so the identical URL works fine from a
shell, which makes this look like the service is down when it isn't.

### Gotcha: n8n denies `$env` in expressions

`{{ $env.WEBHOOK_SECRET }}` fails with `ExpressionError: access to env vars
denied` (n8n runs with `N8N_BLOCK_ENV_ACCESS_IN_NODE` on). The `X-Secret`
header comes from a **Header Auth credential** — "Zara webhook X-Secret",
id `HdGTB8TK6MD2ZZxE`. A fresh n8n needs it recreated and the id repointed.
Bonus: the secret stays out of the repo JSON either way.

### Gotcha: `_trigger_type` and multi-trigger workflows

This workflow has *both* a schedule and a webhook trigger.
`tools/n8n_tools._trigger_type` used to return on the first matching node, so
whenever the schedule trigger sorted earlier it reported `schedule` and
`n8n_run_workflow` refused to fire the workflow from chat. Fixed 2026-08-04 —
webhook now wins over every other trigger, since it is the only one that
answers "can I run this on demand?".

### Gotcha: Built In's JSON-LD is entity-encoded

The page carries a `schema.org` `ItemList`, but the script tag is
`type="application/ld&#x2B;json"` — the `+` is HTML-entity-encoded. A parser
matching the literal `application/ld+json` finds **zero** blocks. The card
parser above is used instead because the JSON-LD lacks company and location.

## Hard rule

**Never auto-apply.** The pipeline shortlists; Owner applies himself.

### the rule was being violated (fixed 2026-08-05)

The ten `job-hunter-*` n8n workflows drove **Skyvern** browser automation and
their node chain ended:

```
Discover -> Filter by Criteria -> Skyvern: Apply -> Was Halted? -> emails
```

That last stretch submitted real applications. An `internshala` run on
2026-08-04 applied to a Machine Learning role at Hope Behind Tails Foundation
and emailed Owner about it. Directly against the rule above.

Fix: the **`Skyvern: Apply` node is disabled** in all ten (not the workflows —
n8n passes data straight through a disabled node, so Discover → Filter →
Summary still runs and `job-hunter-master`'s 09:00 daily digest still
arrives). Discovery is useful; submitting is what broke the rule. All 11
workflows remain active.

Re-enable only on Owner's explicit instruction. Each disabled node carries a
note saying so. To check nothing has silently flipped back:

```bash
source ~/.agent_env
curl -s -H "X-N8N-API-KEY: $N8N_API_KEY" \
  'http://localhost:5678/api/v1/workflows?limit=200' |
python3 -c '
import sys,json,urllib.request,os
k=os.environ["N8N_API_KEY"]
for w in json.load(sys.stdin)["data"]:
    if "job-hunter" not in w["name"]: continue
    r=urllib.request.Request(f"http://localhost:5678/api/v1/workflows/{w[\"id\"]}",
                             headers={"X-N8N-API-KEY":k})
    full=json.load(urllib.request.urlopen(r))
    live=[n["name"] for n in full["nodes"]
          if "apply" in n["name"].lower() and not n.get("disabled")]
    if live: print("RE-ENABLED:", w["name"], live)
'
```

## Gotchas

- Don't key dedup on scraper-supplied volatile fields (URLs with tracking
  params, timestamps). Key on the stable job id or a canonicalised URL.
- Tags are spam. Anything that scores/filters on them gets gamed. Score the
  title.
- `jobs.db` table `jobs`: `id, title, company, url, location, source, tags,
  score, ts, shown, llm_score`. Open read-only (`mode=ro`) when inspecting —
  the live process writes to it.
