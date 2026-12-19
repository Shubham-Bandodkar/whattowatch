# WhatToWatch

Describe what you feel like watching in plain words ("five college friends go somewhere
remote and mysterious things start happening, teen slasher vibe") and get the 5 best-matching
movies, a one-line reason to watch each, and where to stream them in your country.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## How it works

1. **Ingest** movie metadata from the TMDB API into SQLite.
2. **Embed** each movie (title, tagline, genres, keywords, overview) with a local
   sentence-transformers model and store vectors in a FAISS index.
3. **Retrieve** the 30 nearest movies to the user's description, lightly boosted by popularity and rating.
4. **Rerank** with one small LLM call that picks the best 5 from those 30 only and writes a reason for each.
5. **Streaming**: look up TMDB watch providers for the user's country (default India), cached in SQLite.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup | done |
| 1 | TMDB ingestion | done |
| 2 | Embeddings + FAISS index | done |
| 3 | Retrieval CLI | todo |
| 4 | LLM rerank + explanations | todo |
| 5 | Streaming availability | todo |
| 6 | Backend API | todo |
| 7 | Frontend | todo |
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

- One string per movie: `Title (Year) Tagline Genres: ... Keywords: ... Overview`.
- Embedded locally with `BAAI/bge-small-en-v1.5` (384 dims, CPU, about 14 minutes for 37k movies).
  Change it with `EMBEDDING_MODEL` in `.env`.
- Embeddings are cached in SQLite (`embeddings` table) keyed by a hash of each movie's text, so after
  `ingest --refresh` only new or changed movies are embedded again.
- Output: `data/movies.faiss` (exact cosine search), `data/movie_ids.npy` (vector position -> TMDB id),
  `data/index_meta.json`. Files are written to temp names and swapped in at the end.

## Test UI (preview of Phase 3)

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
app/main.py       FastAPI app + test page (app/static/index.html)
tests/
  fake_tmdb.py  offline TMDB stand-in for tests
data/           generated files (git-ignored)
```
