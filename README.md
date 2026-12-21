# Plotline (plotline.co.in)

The repo and Render service are still called `whattowatch`; only the name visitors see changed.

Describe what you feel like watching in plain words ("five college friends go somewhere
remote and mysterious things start happening, teen slasher vibe") and get the 5 best-matching
movies, a one-line reason to watch each, and where to stream them in your country.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## How it works

1. **Ingest** movie metadata from the TMDB API into SQLite.
2. **Embed** each movie (title, tagline, genres, keywords, overview) with a local
   embedding model (bge-small via ONNX Runtime) and store the vectors as a numpy matrix.
3. **Retrieve** the 30 nearest movies to the user's description, lightly boosted by popularity and rating.
4. **Rerank** with one small LLM call that picks the best 5 from those 30 only and writes a reason for each.
5. **Streaming**: look up TMDB watch providers for the user's country (default India), cached in SQLite.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup | done |
| 1 | TMDB ingestion | done |
| 2 | Embeddings + vector index | done |
| 3 | Retrieval CLI | done |
| 4 | LLM rerank + explanations | done (needs your API key to run) |
| 5 | Streaming availability | done (TMDB watch providers, cached a day) |
| 6 | Backend API: limits, cache, errors | done |
| 7 | Frontend | mostly done |
| 8 | Testing and tuning | todo |

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your TMDB_API_KEY
```

Get a free TMDB key at https://www.themoviedb.org/settings/api. Either the v3 "API Key"
or the v4 "API Read Access Token" works.

## Phase 1: ingest movies

```bash
python -m scripts.ingest                     # full run, uses MIN_VOTE_COUNT / MAX_MOVIES from .env
python -m scripts.ingest --max-movies 2000   # quick test run
python -m scripts.ingest --refresh           # re-fetch everything later to update data
```

- Walks TMDB `/discover/movie` year by year (most-voted first), then fetches `/movie/{id}`
  with keywords for each one.
- Keeps only movies with an overview and at least `MIN_VOTE_COUNT` votes (default 50), no adult titles.
- Fetches details with 8 parallel workers (`--workers`), throttled overall to `TMDB_REQUESTS_PER_SECOND`
  (default 20, TMDB allows about 50), and retries on 429 / 5xx.
- Resumable: progress lives in the database, so Ctrl+C and re-run the same command to continue.
- First full run (Dec 2026, MIN_VOTE_COUNT=50, 30 req/s): 37,434 movies stored, 57 skipped, about 35 minutes.

Data lands in `data/movies.db`, table `movies`.

## Phase 2: build the vector index

```bash
python -m scripts.build_index             # embeds new/changed movies only, rebuilds the index
python -m scripts.build_index --rebuild   # re-embed everything (e.g. after changing the text format)
```

- One string per movie: `Tagline Genres: ... Keywords: ... Overview`. The title is left out on
  purpose: title words matched too literally (see Phase 3).
- Embedded locally with `BAAI/bge-small-en-v1.5` (384 dims, CPU, about 14 minutes for 37k movies).
  Change it with `EMBEDDING_MODEL` in `.env`.
- Embeddings are cached in SQLite (`embeddings` table) keyed by a hash of each movie's text, so after
  `ingest --refresh` only new or changed movies are embedded again.
- Output: `data/vectors.npy` (float16, one row per title; search is a plain dot product),
  `data/movie_ids.npy` (vector position -> id), `data/index_meta.json`.
- The model runs through ONNX Runtime, not torch: identical vectors, ~420 MB total app memory
  instead of 1.2 GB. (FAISS was dropped too: numpy searches 57k vectors in ~50 ms.) Files are written to temp names and swapped in at the end.

## Phase 3: retrieval and quality check

```bash
python -m scripts.search "five friends at a cabin, slasher vibe"   # one query, top 30
python -m scripts.search                                          # interactive
python -m scripts.search --eval                                   # score the sample queries
```

`app/retrieval.py` embeds the query, takes the 300 nearest movies, and re-scores them:
`score = similarity + 0.12 * popularity + 0.05 * quality`, where popularity is log-scaled vote count
(0.37 at 50 votes, 1.0 at 40k) and quality is the rating above 6/10. Top 30 go to the LLM in Phase 4.

`scripts/sample_queries.json` holds 12 descriptions with a known right answer. Current result:
12/12 in the top 30, 11/12 in the top 5, 12/12 in the top 10.

| Change | Cabin in the Woods | Dangal | in top 5 |
|---|---|---|---|
| similarity only, title in text | not in top 30 | not in top 30 | 8/12 |
| + popularity/rating blend | #26 | #24 | 10/12 |
| + title removed from text, blend 0.12/0.05 | #3 | #9 | 11/12 |

## Phase 4: LLM rerank and explanations

```bash
python -m scripts.recommend "five friends at a cabin, slasher vibe"
python -m scripts.recommend "less gore, more mystery" --previous "five friends at a cabin, slasher vibe"
```

- `app/rerank.py` sends the query and the 30 candidates (title, year, genres, runtime, rating,
  overview) to Claude Haiku 5.5 (`LLM_MODEL`) in one call at low effort, about 3k tokens in.
- The reply is structured JSON (`{"picks": [{"id", "reason"}]}`) parsed with the SDK's
  `messages.parse`. Picks whose id isn't a candidate are dropped, as are duplicates; max 5.
- Any failure (no key, network, rate limit, refusal, malformed JSON) falls back to the top 5
  search results with `llm_used: false` and the error, so the app never breaks.
- Credentials: `LLM_API_KEY` in `.env`, or leave it empty and use `ant auth login` / `ANTHROPIC_API_KEY`.
- `LLM_PROVIDER=openai_compatible` + `LLM_BASE_URL` works for Groq/OpenRouter-style APIs.

### Names and spellings (added after Phase 4)

Embeddings alone miss names: "movie about prince ashoka" ranked *Aśoka* #162. Two fixes run before
the rerank (`app/recommender.py`):

1. **Query rewrite** (`app/query_rewrite.py`): one small LLM call turns the request into a
   synopsis-style description (expanding names and spelling variants) and lists specific titles
   the request points to. We search with both the user's words and the rewrite.
2. **Fuzzy title match** (`app/titles.py`): words in the query and the LLM's title guesses are
   matched against real titles, ignoring accents and transliteration (`sh`/`s`, `aa`/`a`).
   Common words ("prince", "love") don't count on their own. Matches join the 30 candidates.
3. **TMDB keyword match** (`app/keywords.py`): the rewrite also names plot keywords the way TMDB
   tags films ("video game", "time loop"), and multi-word keywords typed in the query count too.
   Tagged films join the candidates with a small boost. "hindi movie where villan came right out
   of action game" ranked *Ra.One* #692 by embeddings alone; with the "video game" tag it is #1.
   Language and "movie/series" words are also dropped from the text we embed, since the filters
   already cover them.

Both only add movies that exist in the database, and both work (minus the rewrite) without an LLM.

### Remembered scenes: full plots from Wikipedia

TMDB overviews are 2-3 sentences, so "a man escapes prison through a sewer pipe" had nothing to
match. `scripts/import_plots.py` downloads the "Plot" section of each title's English Wikipedia
article (linked through Wikidata; ~60k titles with 20+ votes), and `scripts/embed_passages.py`
gives each 3-sentence passage of well-known titles (200+ votes) its own vector.
At search time (`app/plots.py`):

- **Keyword search over every plot** (SQLite FTS5, BM25): rare shared words ("sewage", "pipe").
- **Meaning search over passages**, only for the ~400 films already in play, so it takes
  milliseconds: "only his shoes and hat are left" matches "killed by a train".
- The best matching passage goes to the picking LLM, which judges whether the scene fits.

The same request always gives the same plot matches; the LLM's memory is no longer needed for
well-documented films. Plot text is CC BY-SA, credited in the footer.

    python -m scripts.import_plots --min-votes 20   # ~1 hour, resumes; builds the keyword index
    python -m scripts.embed_passages                # passage vectors

## Test UI

```bash
uvicorn app.main:app --port 8000
```

Open http://localhost:8000, type a description, and see the top 30 raw matches (no LLM yet)
with their similarity and blended score. The first start takes ~20 s while the model loads.

## Tests

```bash
pytest -q
```

The ingestion test runs against a small fake TMDB server, so it needs no API key or network.

## Project layout

```
app/
  config.py     settings from .env
  db.py         SQLite schema
  tmdb.py       TMDB client (rate limit + retries)
  embeddings.py local embedding model + movie text format
scripts/
  ingest.py     Phase 1
  build_index.py  Phase 2
app/retrieval.py  query -> top 30 (similarity + popularity/rating blend)
app/recommender.py  rewrite -> search + keyword/title matches -> LLM picks
app/guard.py      rate limits + daily LLM budget
app/cache.py      disk cache (answers, streaming platforms, counters)
app/main.py       FastAPI app + web page (app/static/index.html)
tests/
  fake_tmdb.py  offline TMDB stand-in for tests
data/           generated files (git-ignored)
```

### Filters from plain words
"hindi", "bollywood", "korean" and similar words limit the search to that original language;
the LLM rewrite also sets years ("90s"), max runtime ("short") and genres ("sci-fi", "scary").
Language, years and runtime are hard filters. Genres only boost films tagged with that genre,
because TMDB's genre tags are incomplete.

### TV shows
TV shows live in the same `movies` table with `media_type = 'tv'`, under their negative TMDB id
(TMDB tv/1396 is stored as -1396) because movie and TV ids overlap. Fetch them with:

    python -m scripts.ingest --tv --min-votes 10 --max-movies 25000
    python -m scripts.build_index

Words like "series", "show", "web series", "sitcom" or "k-drama" search only TV shows;
"movie" or "film" searches only movies; otherwise both are searched.

## Phase 6: protecting a public site

Every AI search makes two LLM calls, so the API guards your free quota (`app/guard.py`):

| Protection | Default | Setting in `.env` |
|---|---|---|
| AI searches per visitor | 10 a minute, 100 a day | `AI_SEARCHES_PER_MINUTE`, `AI_SEARCHES_PER_DAY` |
| Browse 30 per visitor (no LLM) | 60 a minute | `SEARCHES_PER_MINUTE` |
| LLM calls for the whole site | 2,000 a day (resets 00:00 UTC) | `LLM_DAILY_CAP` |

Over a visitor limit, the API answers 429 with a friendly message. Over the site cap, searches
still work but return plain search results without AI picks. Visitors are told by IP address
(the first `X-Forwarded-For` entry behind Render's proxy). 0 turns a limit off.

`app/cache.py` keeps a small SQLite cache in `data/cache.db`: AI answers for 7 days (a repeat
search costs no LLM calls) and streaming platforms for 24 hours. It also holds the daily LLM
counter. Delete the file any time to start fresh. On Render's free plan the disk is wiped when
the server restarts or wakes from sleep, so the cache and counter start over then.

Other changes: queries are trimmed and must be 3 to 300 characters; unexpected errors are
logged and shown as a short message; `/api/health` shows the title count, today's LLM calls and
the cache size. Memory stays around 380 MB under 12 searches at once (the vectors are
memory-mapped, searches run one at a time, and freed memory is returned after each request).

## Deploying (Render + your own domain)

The app runs as one Docker container: `Dockerfile` installs the small runtime, downloads the
embedding model at build time and copies in `deploy/data/` (titles + vectors, ~78 MB, committed to
git). The full `data/` folder stays local and git-ignored.

After a data refresh (`ingest` + `build_index`), update the deploy copy and push:

    python -m scripts.export_deploy_data
    python -m scripts.import_remakes      # remake links from Wikidata -> app/data/remakes.json
    git add deploy/data app/data && git commit -m "Refresh data" && git push

`render.yaml` describes the Render service (Docker, Singapore region, health check, env vars).
Secrets (`LLM_API_KEY`, `TMDB_API_KEY`) are entered in the Render dashboard, never committed.

