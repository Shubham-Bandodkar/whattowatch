"""Phase 3: query text -> embed -> nearest movies/shows, lightly boosted by popularity and rating."""
import json
import math
import sqlite3
from functools import lru_cache

import numpy as np

from app import config
from app.embeddings import embed_query, get_model
from app.filters import Filters

INDEX_PATH = config.DB_PATH.parent / "movies.faiss"
IDS_PATH = config.DB_PATH.parent / "movie_ids.npy"

# Blend weights. Similarity scores mostly sit between 0.55 and 0.75, so small
# boosts are enough to lift well-known films over obscure ones without overriding relevance.
POPULARITY_WEIGHT = 0.12
RATING_WEIGHT = 0.05
GENRE_WEIGHT = 0.12      # boost for films tagged with a genre the user asked for ("sci-fi")
POOL_SIZE = 300          # nearest neighbours to re-score before cutting to top_k


@lru_cache(maxsize=1)
def load_index():
    get_model()   # load torch before faiss (avoids an OpenMP clash on macOS)
    import faiss
    faiss.omp_set_num_threads(1)
    return faiss.read_index(str(INDEX_PATH)), np.load(IDS_PATH)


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


@lru_cache(maxsize=1)
def _all_vectors() -> np.ndarray:
    """Every movie vector as one matrix (about 57 MB), for filtered searches."""
    index, _ = load_index()
    return index.reconstruct_n(0, index.ntotal)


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
    index, ids = load_index()
    positions = _allowed_positions(filters) if filters and not filters.is_empty() else None
    if positions is not None and len(positions) == 0:
        return []
    by_id: dict[int, float] = {}
    for q in dict.fromkeys(q for q in queries if q):  # skip blanks and duplicates
        qv = embed_query(q)
        if positions is None:
            sims, pos = index.search(qv, POOL_SIZE)
            pairs = zip(sims[0], pos[0])
        else:
            sims = _all_vectors()[positions] @ qv[0]
            best = np.argsort(-sims)[:POOL_SIZE]
            pairs = zip(sims[best], positions[best])
        for s, p in pairs:
            if p >= 0:
                mid = int(ids[p])
                by_id[mid] = max(by_id.get(mid, -1.0), float(s))
    return _movies_with_scores(by_id, filters.genres if filters else None)[:top_k]


def get_movies(movie_ids: list[int], query: str, genres: list[str] | None = None) -> list[dict]:
    """Specific movies (e.g. title matches), scored against the query like search results."""
    index, ids = load_index()
    position = {int(m): i for i, m in enumerate(ids)}
    q = embed_query(query)[0]
    by_id = {m: float(np.dot(q, index.reconstruct(position[m]))) for m in movie_ids if m in position}
    return _movies_with_scores(by_id, genres)
