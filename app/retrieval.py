"""Phase 3: query text -> embed -> nearest movies/shows, lightly boosted by popularity and rating."""
import json
import math
import sqlite3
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
POOL_SIZE = 300          # nearest neighbours to re-score before cutting to top_k


@lru_cache(maxsize=1)
def load_index():
    """(vectors, ids): every title's vector (float16, ~44 MB in memory) and the matching ids.
    A plain dot product over 57k vectors takes ~50 ms, so no vector database is needed."""
    get_model()
    return np.load(VECTORS_PATH), np.load(IDS_PATH)


def _similarities(vectors: np.ndarray, rows: np.ndarray | None, q: np.ndarray) -> np.ndarray:
    """Cosine similarity of q to each row, in float32, a chunk at a time to keep memory low."""
    n = len(vectors) if rows is None else len(rows)
    out = np.empty(n, dtype="float32")
    for start in range(0, n, 8192):
        part = vectors[start:start + 8192] if rows is None else vectors[rows[start:start + 8192]]
        out[start:start + 8192] = part.astype("float32") @ q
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


def search_many(queries: list[str], top_k: int = 30, filters: Filters | None = None) -> list[dict]:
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
    for q in dict.fromkeys(q for q in queries if q):  # skip blanks and duplicates
        qv = embed_query(q)[0]
        pool = np.arange(len(ids)) if positions is None else positions
        sims = _similarities(vectors, positions, qv)
        best = np.argsort(-sims)[:POOL_SIZE]
        for s, p in zip(sims[best], pool[best]):
            mid = int(ids[p])
            by_id[mid] = max(by_id.get(mid, -1.0), float(s))
    return _movies_with_scores(by_id, filters.genres if filters else None)[:top_k]


def get_movies(movie_ids: list[int], query: str, genres: list[str] | None = None) -> list[dict]:
    """Specific movies (e.g. title matches), scored against the query like search results."""
    vectors, ids = load_index()
    position = {int(m): i for i, m in enumerate(ids)}
    q = embed_query(query)[0]
    by_id = {m: float(vectors[position[m]].astype("float32") @ q) for m in movie_ids if m in position}
    return _movies_with_scores(by_id, genres)
