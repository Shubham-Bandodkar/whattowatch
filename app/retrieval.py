"""Phase 3: query text -> embed -> nearest movies, lightly boosted by popularity and rating."""
import json
import math
import sqlite3
from functools import lru_cache

import numpy as np

from app import config
from app.embeddings import embed_query, get_model

INDEX_PATH = config.DB_PATH.parent / "movies.faiss"
IDS_PATH = config.DB_PATH.parent / "movie_ids.npy"

# Blend weights. Similarity scores mostly sit between 0.55 and 0.75, so small
# boosts are enough to lift well-known films over obscure ones without overriding relevance.
POPULARITY_WEIGHT = 0.10
RATING_WEIGHT = 0.04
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


def search(query: str, top_k: int = 30) -> list[dict]:
    index, ids = load_index()
    sims, positions = index.search(embed_query(query), POOL_SIZE)
    by_id = {int(ids[p]): float(s) for s, p in zip(sims[0], positions[0]) if p >= 0}

    with _db() as conn:
        rows = conn.execute(f"SELECT * FROM movies WHERE id IN ({','.join('?' * len(by_id))})",
                            list(by_id)).fetchall()
    results = []
    for r in rows:
        sim = by_id[r["id"]]
        results.append({
            "id": r["id"], "title": r["title"], "year": r["year"], "rating": r["rating"],
            "vote_count": r["vote_count"], "runtime": r["runtime"], "overview": r["overview"],
            "genres": json.loads(r["genres"] or "[]"), "poster_path": r["poster_path"],
            "similarity": round(sim, 4),
            "score": round(blended_score(sim, r["vote_count"], r["rating"]), 4),
        })
    results.sort(key=lambda m: m["score"], reverse=True)
    return results[:top_k]
