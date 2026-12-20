""""Surprise me": one random, well-rated title for a mood. No LLM and no embeddings, just SQLite."""
import json
import random
import sqlite3

from app import config
from app.providers import keep_on_services
from app.retrieval import _movies_with_scores

# mood id -> (label, genres: a title needs at least one, keywords: a title needs one if given,
#             genres that rule a title out)
MOODS = {
    "laugh":    ("😂 Make me laugh", ["Comedy"], [], ["Horror", "War", "Documentary"]),
    "feelgood": ("🌈 Feel-good", ["Family", "Animation", "Comedy", "Music"], [], ["Horror", "War", "Crime", "Thriller"]),
    "romance":  ("💕 Romantic", ["Romance"], [], ["Horror", "War"]),
    "cry":      ("😢 A good cry", ["Drama"], ["tragedy", "grief", "terminal illness", "death of loved one", "loss of loved one",
                                               "tearjerker", "cancer", "father daughter relationship", "mother son relationship"], ["Horror", "Comedy"]),
    "thrill":   ("😰 On the edge of my seat", ["Thriller", "Crime"], [], ["Animation", "Family", "Comedy"]),
    "scared":   ("👻 Scare me", ["Horror"], [], ["Comedy", "Animation", "Family"]),
    "mind":     ("🤯 Mind-bending", ["Science Fiction", "Mystery", "Fantasy"],
                 ["time travel", "twist ending", "dream", "parallel world", "time loop", "alternate reality", "artificial intelligence",
                  "memory", "simulation", "psychological thriller", "multiverse", "nonlinear timeline"], ["Animation", "Family"]),
    "action":   ("💥 Pure adrenaline", ["Action"], [], ["Animation", "Family", "Documentary"]),
    "true":     ("📜 True story", ["History", "Drama", "Documentary"], ["based on true story", "biography", "true crime", "based on real person"], []),
}
MIN_VOTES = 300           # well known enough to trust the rating
MIN_VOTES_SMALL = 50      # for languages with fewer votes on TMDB (Hindi, Korean, ...)
ENOUGH = 10               # fewer matches than this: loosen the bar (next level)
LEVELS = [(7.0, MIN_VOTES, True), (6.5, 100, True), (6.3, 20, False)]   # (min rating, min votes, need keywords)
POOL = 40                 # random candidates to check against the visitor's apps


def _matching_ids(mood, media_type, language, exclude, min_rating, min_votes, use_keywords) -> list[int]:
    _, genres, keywords, banned = MOODS[mood]
    where = ["rating >= ?", "vote_count >= ?"]
    params: list = [min_rating, min_votes]
    where.append("(" + " OR ".join("genres LIKE ?" for _ in genres) + ")")
    params += [f'%"{g}"%' for g in genres]
    if keywords and use_keywords:
        where.append("(" + " OR ".join("lower(keywords) LIKE ?" for _ in keywords) + ")")
        params += [f'%"{k}"%' for k in keywords]
    for g in banned:
        where.append("genres NOT LIKE ?"); params.append(f'%"{g}"%')
    if media_type in ("movie", "tv"):
        where.append("media_type = ?"); params.append(media_type)
    if language != "any":
        where.append("original_language = ?"); params.append(language)
    if exclude:
        where.append(f"id NOT IN ({','.join('?' * len(exclude))})"); params += exclude
    conn = sqlite3.connect(config.DB_PATH)
    ids = [r[0] for r in conn.execute(f"SELECT id FROM movies WHERE {' AND '.join(where)}", params)]
    conn.close()
    return ids


def surprise(mood: str, media_type: str = "any", language: str = "any",
             services: list[str] | None = None, exclude: list[int] | None = None) -> dict | None:
    """One random title for the mood, or None if nothing fits. `exclude`: ids shown already."""
    ids: list[int] = []
    # Strict first; when a language has few titles (Hindi horror), loosen the bar step by step
    for min_rating, min_votes, use_keywords in LEVELS:
        if language not in ("any", "en"):
            min_votes = min(min_votes, MIN_VOTES_SMALL)
        ids = _matching_ids(mood, media_type, language, exclude, min_rating, min_votes, use_keywords)
        if len(ids) >= ENOUGH:
            break
    if not ids:
        return None
    picks = random.sample(ids, min(POOL if services else 1, len(ids)))
    movies = {m["id"]: m for m in _movies_with_scores({i: 0.0 for i in picks})}
    ordered = [movies[i] for i in picks if i in movies]
    found = keep_on_services(ordered, services or [], 1)
    return {**found[0], "match": "surprise", "reason": None, "pool": len(ids)} if found else None
