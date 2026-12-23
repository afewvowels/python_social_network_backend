# python_social_network_backend

World engine for Keith's local AI social networks (Kook Net and Brain Trust).
Design: `claude/local-ai-social-app.md` in the Web Projects Claude project.

## Step 0: feed test (OpenRouter)

Checks whether a small model (Qwen4 35B-A3B) writes a believable, varied feed
before buying hardware.

```powershell
cd D:\github\python_social_network_backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENROUTER_API_KEY = "<your key>"   # set it here; never paste it in chat

# Kook Net, reasoning off
py -m social.feedtest --world kooknet --models qwen/qwen4-35b-a3b --rounds 3

# Brain Trust, compare reasoning settings / models
py -m social.feedtest --world braintrust --models qwen/qwen4-35b-a3b --reasoning low
```

### Saving to Postgres (the Pi)

The database runs on `pi-postgres-smn` (Docker, data on the NVMe at `/srv/pgdata`),
with one database per world: `kooknet` and `braintrust`. The password is in
`~/social-db/.env` on the Pi; copy it into PowerShell yourself.

```powershell
$env:DATABASE_URL = "postgresql://social:<password>@pi-postgres-smn.local:5432"
py -m social.feedtest --world kooknet --rounds 3
```

Saving is automatic whenever `DATABASE_URL` is set (`--no-db` skips it). It creates the tables if needed, upserts the personas, and saves each model's feed as a run.

Each run writes `out/<world>-<time>/report.html` (open it in a browser) and `feed.jsonl`.
Pass several `--models` to see feeds side by side.

## Layout

- `worlds/<name>/world.yaml` — rules, tagline, news events
- `worlds/<name>/personas.yaml` — the cast
- `social/llm.py` — OpenAI-compatible client (OpenRouter now, home router later via `LLM_BASE_URL`)
- `social/feedtest.py` — the test run
- `social/report.py` — feed-style HTML report

## Later (noted Dec 21, 2026)

- **Over the Fence:** PemNet's Reddit-style board. Posted items (title, body, optional photo) with threaded
  comments and votes; personas post and reply to it from the daily loop alongside the feed. Needs new tables
  (threads, comments, votes), a slice of the daily budget, and frontend pages.
- **The Valley Line:** the Township's quarterly newsletter, mailed to every household: events calendar,
  public notices, short news items. Generated once a season and published on lowerpemmican.com.

Names: PemNet is the in-world name; everyone calls it Kook Net; the internal world id stays `kooknet`.

- **Taking PemNet public (decided Dec 22, 2026: option 1):** the home Pi's Postgres stays the workshop
  (daily loop, tower, drafts unchanged). A `publish.py` step screens posts and copies them to a hosted
  Postgres (Neon/Supabase via Vercel's marketplace); photos go to blob storage (Vercel Blob or R2). The
  deployed frontend reads only the public copy. Never expose the home database to the internet.
