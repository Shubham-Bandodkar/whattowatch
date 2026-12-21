"""Phase 3: query text -> embed -> nearest movies/shows, lightly boosted by popularity and rating."""
import json
import math
import ctypes
import sqlite3
import sys
import threading
from functools import lru_cache

import numpy as np

from app import config
from app.embeddings import embed_query, get_model
from app.filters import Filters

VECTORS_PATH = config.DB_PATH.parent / "vectors.npy"
IDS_PATH = config.DB_PATH.parent / "movie_ids.npy"

# Blend weights. Similarity scores mostly sit between 0.55 and 0.75, so small
# boosts are enough to lift well-known films over obscure ones without overriding relevance.
POPULARITY_WEIGHT = 0.12
RATING_WEIGHT = 0.05
GENRE_WEIGHT = 0.12      # boost for films tagged with a genre the user asked for ("sci-fi")
SAME_LANGUAGE_WEIGHT = 0.08   # "More like this": same original language
SHARED_GENRE_WEIGHT = 0.03    # ... and per shared genre (at most 2)
TWIST_WEIGHT = 0.65      # "like X but Y": how far Y pulls away from X (1 = halfway)
POOL_SIZE = 300          # nearest neighbours to re-score before cutting to top_k

# One search at a time. Each search briefly needs ~20-40 MB (model run + score arrays); eight at
# once pushed the server past Render's 512 MB free limit. A search takes ~0.1 s, so queueing is
# barely noticeable, and LLM calls (the slow part) still run in parallel.
search_lock = threading.RLock()   # re-entrant: the recommender holds it around a whole search


@lru_cache(maxsize=1)
def load_index():
    """(vectors, ids): every title's vector (float16, ~44 MB in memory) and the matching ids.
    A plain dot product over 57k vectors takes ~50 ms, so no vector database is needed."""
    get_model()
    # Memory-mapped: the OS keeps the file in its page cache, which it can reclaim under
    # pressure, instead of 75 MB of fixed process memory (matters on a 512 MB server).
    return np.load(VECTORS_PATH, mmap_mode="r"), np.load(IDS_PATH)


CHUNK = 8192
# Reused scratch buffers (guarded by search_lock). Allocating fresh 12 MB arrays on every
# search made memory creep up by ~50 MB per 100 searches as the allocator kept the freed space.
_buf16: np.ndarray | None = None
_buf32: np.ndarray | None = None


def _similarities(vectors: np.ndarray, rows: np.ndarray | None, q: np.ndarray) -> np.ndarray:
    """Cosine similarity of q to each row, in float32, a chunk at a time to keep memory low."""
    global _buf16, _buf32
    if _buf16 is None or _buf16.shape[1] != vectors.shape[1]:
        _buf16 = np.empty((CHUNK, vectors.shape[1]), dtype=vectors.dtype)
        _buf32 = np.empty((CHUNK, vectors.shape[1]), dtype="float32")
    n = len(vectors) if rows is None else len(rows)
    out = np.empty(n, dtype="float32")
    for start in range(0, n, CHUNK):
        size = min(CHUNK, n - start)
        if rows is None:
            part = vectors[start:start + size]
        else:
            part = np.take(vectors, rows[start:start + size], axis=0, out=_buf16[:size])
        np.copyto(_buf32[:size], part, casting="unsafe")
        np.matmul(_buf32[:size], q, out=out[start:start + size])
    return out


def _db():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def blended_score(similarity: float, vote_count: int, rating: float) -> float:
    popularity = math.log10(max(vote_count, 1)) / 4.6        # ~0.37 at 50 votes, ~1.0 at 40k
    quality = max(min((rating or 0) - 6.0, 4.0), -3.0) / 4.0   # 0 at 6/10, 1 at 10/10
    return similarity + POPULARITY_WEIGHT * popularity + RATING_WEIGHT * quality


def _movies_with_scores(by_id: dict[int, float], genres: list[str] | None = None) -> list[dict]:
    """Load movies from SQLite and attach similarity + blended score, best first."""
    if not by_id:
        return []
    with _db() as conn:
        rows = conn.execute(f"SELECT * FROM movies WHERE id IN ({','.join('?' * len(by_id))})",
                            list(by_id)).fetchall()
    results = []
    for r in rows:
        sim = by_id[r["id"]]
        movie_genres = json.loads(r["genres"] or "[]")
        boost = GENRE_WEIGHT if genres and set(genres) & set(movie_genres) else 0.0
        results.append({
            "id": r["id"], "title": r["title"], "year": r["year"], "rating": r["rating"],
            "vote_count": r["vote_count"], "runtime": r["runtime"], "overview": r["overview"],
            "genres": movie_genres, "poster_path": r["poster_path"],
            "language": r["original_language"],
            "media_type": r["media_type"], "tmdb_id": abs(r["id"]),
            "seasons": r["seasons"], "episodes": r["episodes"],
            "similarity": round(sim, 4),
            "score": round(blended_score(sim, r["vote_count"], r["rating"]) + boost, 4),
        })
    results.sort(key=lambda m: m["score"], reverse=True)
    return results


def search(query: str, top_k: int = 30) -> list[dict]:
    """Nearest movies to one query text, re-scored with the popularity/rating blend."""
    return search_many([query], top_k)


def _allowed_positions(filters: Filters) -> np.ndarray:
    _, ids = load_index()
    where, params = filters.sql()
    with _db() as conn:
        allowed = {r[0] for r in conn.execute(f"SELECT id FROM movies WHERE {where}", params)}
    return np.array([i for i, m in enumerate(ids) if int(m) in allowed], dtype="int64")


try:   # Linux only (Render); a no-op on macOS
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim if sys.platform.startswith("linux") else None
except OSError:
    _malloc_trim = None


def release_memory() -> None:
    """Hand freed memory back to the OS; called after each API request (app/main.py). Without this, memory crept up ~100 MB per 150 searches
    (freed space from the model run and score arrays was kept, not reused), which would
    eventually hit Render's 512 MB limit. Takes about a millisecond."""
    if _malloc_trim:
        _malloc_trim(0)


def search_many(queries: list[str], top_k: int = 30, filters: Filters | None = None,
                query_vectors: list[np.ndarray] | None = None) -> list[dict]:
    with search_lock:
        return _search_many(queries, top_k, filters, query_vectors)


def title_vector(movie_id: int) -> np.ndarray | None:
    """A title's own stored vector (as used for "More like this"), or None if it has none."""
    vectors, ids = load_index()
    where = np.nonzero(ids == movie_id)[0]
    return vectors[where[0]].astype("float32") if len(where) else None


def steer(movie_id: int, twist: str | None) -> np.ndarray | None:
    """'Like X but Y': halfway between X's vector and Y's meaning, so results keep X's story
    and feel but lean toward Y. Without Y, X's own vector."""
    v = title_vector(movie_id)
    if v is None or not twist:
        return v
    mixed = v / np.linalg.norm(v) + TWIST_WEIGHT * embed_query(twist)[0]
    return (mixed / np.linalg.norm(mixed)).astype("float32")


def _search_many(queries: list[str], top_k: int = 30, filters: Filters | None = None,
                 query_vectors: list[np.ndarray] | None = None) -> list[dict]:
    """Search with several phrasings of the same request; each movie keeps its best similarity.

    With filters (language, years, runtime), only matching movies are searched: we score that
    subset directly, so e.g. all 649 Hindi films are considered, not just Hindi films that
    happen to be in the overall top 300.
    """
    vectors, ids = load_index()
    positions = _allowed_positions(filters) if filters and not filters.is_empty() else None
    if positions is not None and len(positions) == 0:
        return []
    by_id: dict[int, float] = {}
    texts = dict.fromkeys(q for q in queries if q)   # skip blanks and duplicates
    for qv in [embed_query(q)[0] for q in texts] + list(query_vectors or []):
        pool = np.arange(len(ids)) if positions is None else positions
        sims = _similarities(vectors, positions, qv)
        best = np.argsort(-sims)[:POOL_SIZE]
        for s, p in zip(sims[best], pool[best]):
            mid = int(ids[p])
            by_id[mid] = max(by_id.get(mid, -1.0), float(s))
    return _movies_with_scores(by_id, filters.genres if filters else None)[:top_k]


def get_movies(movie_ids: list[int], query: str, genres: list[str] | None = None) -> list[dict]:
    """Specific movies (e.g. title matches), scored against the query like search results."""
    with search_lock:
        return _get_movies(movie_ids, query, genres)


def _get_movies(movie_ids: list[int], query: str, genres: list[str] | None = None) -> list[dict]:
    vectors, ids = load_index()
    position = {int(m): i for i, m in enumerate(ids)}
    q = embed_query(query)[0]
    by_id = {m: float(vectors[position[m]].astype("float32") @ q) for m in movie_ids if m in position}
    return _movies_with_scores(by_id, genres)


def similar_to(movie_id: int, top_k: int = 5, exclude: set[int] | None = None) -> list[dict]:
    """Titles closest in story and feel to one title, using its own vector (no LLM needed)."""
    with search_lock:
        vectors, ids = load_index()
        where = np.nonzero(ids == movie_id)[0]
        if not len(where):
            return []
        q = vectors[where[0]].astype("float32")
        sims = _similarities(vectors, None, q)
        best = np.argsort(-sims)[:POOL_SIZE]
        skip = (exclude or set()) | {movie_id}
        by_id = {int(ids[p]): float(sims[p]) for p in best if int(ids[p]) not in skip}
        with _db() as conn:
            src = conn.execute("SELECT original_language, genres FROM movies WHERE id = ?", (movie_id,)).fetchone()
        results = _movies_with_scores(by_id)
    # Story similarity alone mixes in far-off picks (Kal Ho Naa Ho -> Friends), so titles in
    # the same language and genres rank higher.
    src_genres = set(json.loads(src["genres"] or "[]"))
    for m in results:
        m["score"] = round(m["score"] + SAME_LANGUAGE_WEIGHT * (m["language"] == src["original_language"])
                           + SHARED_GENRE_WEIGHT * min(len(src_genres & set(m["genres"])), 2), 4)
    return sorted(results, key=lambda m: m["score"], reverse=True)[:top_k]
