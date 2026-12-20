"""Fuzzy title matching, so names and spelling variants find the right movie.

Embeddings miss things like "ashoka" vs the stored title "Aśoka". This matches words in
the query (and titles the LLM guesses) against all movie titles, ignoring accents, case,
punctuation and common transliteration differences ("sh"/"s", "aa"/"a", ...).
Only titles that exist in our database can come back, so nothing is invented.
"""
import re
import sqlite3
import unicodedata
from collections import Counter
from functools import lru_cache

from rapidfuzz import fuzz, process

from app import config

MIN_SCORE = 90           # 0-100 similarity; 90 allows a letter or two of difference
COMMON_WORD_SHARE = 0.001  # words in more than 0.1% of overviews ("prince", "love") don't probe titles on their own


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    for a, b in (("sh", "s"), ("ph", "f"), ("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v")):
        text = text.replace(a, b)
    return " ".join(text.split())


@lru_cache(maxsize=1)
def _catalog():
    """(movie ids, normalized titles, years, vote counts, set of common words) loaded once.
    Rows are streamed, not loaded all at once: the overviews alone are ~30 MB of text."""
    ids, titles, years, votes, doc_freq = [], [], [], [], Counter()
    conn = sqlite3.connect(config.DB_PATH)
    for mid, title, year, vote_count, overview in conn.execute(
            "SELECT id, title, year, vote_count, overview FROM movies"):
        ids.append(mid); titles.append(normalize(title)); years.append(year); votes.append(vote_count)
        doc_freq.update(set(normalize(overview or "").split()))
    conn.close()
    common = {w for w, n in doc_freq.items() if n > COMMON_WORD_SHARE * len(ids)}
    return ids, titles, years, votes, common


def _best_matches(text: str, limit: int, year: int | None = None) -> list[tuple[int, float]]:
    ids, titles, years, votes, _ = _catalog()
    hits = process.extract(text, titles, scorer=fuzz.ratio, score_cutoff=MIN_SCORE, limit=limit * 3)
    # Best score first; then a matching year; then the better-known film
    hits.sort(key=lambda h: (h[1], year is not None and years[h[2]] == year, votes[h[2]]), reverse=True)
    return [(ids[h[2]], h[1]) for h in hits[:limit]]


def titles_in_query(query: str, limit: int = 3) -> list[int]:
    """Movie ids whose title appears (fuzzily) in the query, e.g. "prince ashoka" -> Aśoka."""
    common = _catalog()[4]
    words = normalize(query).split()
    found: dict[int, float] = {}
    for n in (4, 3, 2, 1):
        for i in range(len(words) - n + 1):
            phrase_words = words[i:i + n]
            if all(w in common for w in phrase_words) or len(" ".join(phrase_words)) < 4:
                continue  # "the movie", "prince", "love": too common to mean a title
            for mid, score in _best_matches(" ".join(phrase_words), limit=2):
                if n == 1 and score < 100:
                    continue  # one word must match a title exactly ("asoka"), not just closely ("trains")
                found[mid] = max(found.get(mid, 0), score)
    return sorted(found, key=found.get, reverse=True)[:limit]


def lookup_titles(guesses: list[str], limit_each: int = 1) -> list[int]:
    """Movie ids for titles the LLM suggested, like "Asoka (2001)". Unknown titles are ignored."""
    found = []
    for g in guesses:
        m = re.search(r"\((\d{4})\)\s*$", g)
        year = int(m.group(1)) if m else None
        title = re.sub(r"\(\d{4}\)\s*$", "", g)
        for mid, _ in _best_matches(normalize(title), limit=limit_each, year=year):
            if mid not in found:
                found.append(mid)
    return found
