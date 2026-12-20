"""TMDB keyword matching: "video game", "time travel", "serial killer"...

Short queries about one idea ("villain came out of an action game") often embed poorly,
but TMDB has already tagged the films with that idea. So we look the idea up directly:
keywords come from the LLM rewrite, plus multi-word keywords spelled out in the query.
"""
import json
import re
import sqlite3
from functools import lru_cache

from app import config
from app.filters import Filters

MAX_KEYWORDS = 6
MAX_HITS_PER_KEYWORD = 40     # most-voted films per keyword; plenty for 30 candidates


@lru_cache(maxsize=1)
def multiword_keywords() -> frozenset[str]:
    """Every TMDB keyword with 2+ words ("video game"), for spotting them in a query
    without the LLM. Single words ("love", "murder") match too much to use this way."""
    found = set()
    with sqlite3.connect(config.DB_PATH) as conn:
        for (kw,) in conn.execute("SELECT keywords FROM movies WHERE keywords IS NOT NULL"):
            for k in json.loads(kw or "[]"):
                if " " in k:
                    found.add(k.lower())
    return frozenset(found)


def keywords_in_text(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    vocab = multiword_keywords()
    grams = (" ".join(words[i:i + n]) for n in (3, 2) for i in range(len(words) - n + 1))
    return list(dict.fromkeys(g for g in grams if g in vocab))


def keyword_hits(keywords: list[str], filters: Filters | None) -> dict[int, int]:
    """id -> how many of the keywords the title is tagged with, within the filters."""
    keywords = [k.strip().lower() for k in keywords if k.strip()][:MAX_KEYWORDS]
    if not keywords:
        return {}
    where, params = filters.sql() if filters and not filters.is_empty() else ("1", [])
    hits: dict[int, int] = {}
    with sqlite3.connect(config.DB_PATH) as conn:
        for k in keywords:
            # keywords are stored as a JSON list, so '"video game"' matches the whole keyword only
            rows = conn.execute(
                f"SELECT id FROM movies WHERE ({where}) AND lower(keywords) LIKE ? "
                f"ORDER BY vote_count DESC LIMIT {MAX_HITS_PER_KEYWORD}",
                params + [f'%{json.dumps(k)}%'])
            for (mid,) in rows:
                hits[mid] = hits.get(mid, 0) + 1
    return hits
