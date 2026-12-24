"""Fuzzy title matching, so names and spelling variants find the right movie.

Embeddings miss things like "ashoka" vs the stored title "Aśoka". This matches words in
the query (and titles the LLM guesses) against all movie titles, ignoring accents, case,
punctuation and common transliteration differences ("sh"/"s", "aa"/"a", ...).
Only titles that exist in our database can come back, so nothing is invented.
"""
import bisect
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
    text = re.sub(r"['’]", "", text)   # "don't" -> "dont", "schindler's" -> "schindlers"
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


# Words people add around a title: "kal ho naa ho movie", "watch money heist series 2017"
FILLER = re.compile(r"^(?:watch |movie |film |show )+|(?: (?:the )?(?:movie|film|tv show|show|web series|series|season \d+))+$|(?: (?:19|20)\d\d)$")
EXACT_SCORE = 92          # whole query vs whole title; allows small spelling differences
MIN_PREFIX_VOTES = 20     # a title matched by its start only must be known at all
OTHER_VERSION_SHARE = 0.02 # another film with the same title shows if it has 2% of the main one's votes
WELL_KNOWN_VOTES = 300    # a title made only of everyday words needs this many votes to count


@lru_cache(maxsize=1)
def _short_titles() -> list[str]:
    """Titles cut at a colon or dash: "Lagaan: Once Upon a Time in India" -> "lagaan".
    Titles without one are left empty, so they only match through the full title."""
    conn = sqlite3.connect(config.DB_PATH)
    raw = [t for (t,) in conn.execute("SELECT title FROM movies")]
    conn.close()
    out = []
    for t in raw:
        short = re.split(r":| - | \u2013 ", t, maxsplit=1)
        out.append(normalize(short[0]) if len(short) > 1 else "")
    return out


def exact_title(query: str, limit: int = 3) -> list[int]:
    """Movie ids when the whole query is a title ("kal ho na ho" -> Kal Ho Naa Ho), best known first.

    Empty when the query reads like a description. A title made only of everyday words
    ("Romantic Comedy", "Love") counts only when it is well known, so "romantic comedy"
    still gets normal recommendations."""
    text = normalize(query)
    year_m = re.search(r"\b((?:19|20)\d\d)$", text)
    year = int(year_m.group(1)) if year_m else None
    for _ in range(3):   # filler can be at both ends
        text = FILLER.sub("", text).strip()
    if len(text) < 2 or len(text.split()) > 8:
        return []
    ids, titles, years, votes, common = _catalog()
    everyday = all(w in common for w in text.split())

    def usable(i):   # a title of everyday words must be well known, or the year asked for
        return not everyday or votes[i] >= WELL_KNOWN_VOTES or years[i] == year

    # 1. The whole title matches: "kal ho na ho" -> "Kal Ho Naa Ho"
    #    With or without a leading "the": "avengers" -> "The Avengers", not "Avenger"
    variants = [text, text[4:] if text.startswith("the ") else "the " + text]
    best: dict[int, float] = {}
    for v in variants:
        for _, score, i in process.extract(v, titles, scorer=fuzz.ratio, score_cutoff=EXACT_SCORE, limit=10):
            if usable(i):
                best[i] = max(best.get(i, 0), score)
    hits = [(None, score, i) for i, score in best.items()]
    if hits:
        # Closest spelling first, then the asked-for year, then the better-known version
        hits.sort(key=lambda h: (round(h[1]), years[h[2]] == year, votes[h[2]]), reverse=True)
        # Other versions only when they match as closely ("The Office" 2005 and 2001, not "3 Idiotas")
        # and are not obscure next to the main one (skips the 1973 "Matrix" after "The Matrix")
        top = hits[0]
        return [ids[h[2]] for h in hits if round(h[1]) == round(top[1])
                and (h is top or votes[h[2]] >= max(MIN_PREFIX_VOTES, OTHER_VERSION_SHARE * votes[top[2]]))][:limit]

    # 2. The start of a title: "lagaan" -> "Lagaan: Once Upon a Time in India",
    #    "harry potter" -> the Harry Potter films. Best known first.
    found = {h[2] for h in process.extract(text, _short_titles(), scorer=fuzz.ratio, score_cutoff=EXACT_SCORE, limit=10)}
    if len(text) >= 5:
        found |= {i for i, t in enumerate(titles) if t.startswith(text + " ")}
    found = [i for i in found if usable(i) and votes[i] >= MIN_PREFIX_VOTES]
    found.sort(key=lambda i: (years[i] == year, votes[i]), reverse=True)
    return [ids[i] for i in found[:limit]]


SUGGEST_FUZZY_FROM = 4   # characters typed before typo-tolerant matching kicks in
SUGGEST_FUZZY_SCORE = 88
INDIAN_LANGUAGES = ("hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as", "ur")
INDIAN_BOOST = 3         # most visitors are in India: an Indian title counts as 3x as well known
TYPED_START_BOOST = 3    # the real title starts with exactly what was typed
WHOLE_WORD_BOOST = 2     # ...and as a whole word
SUGGEST_RERANK = 60      # best-known prefix matches that get the finer ranking


def plain(text: str) -> str:
    """Lowercase, accents and punctuation removed, but no spelling folding ("Bāhubali" -> "bahubali")."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _conn_titles(movie_ids: list[int]) -> list[tuple[int, str]]:
    """Titles as written, for a few movie ids."""
    if not movie_ids:
        return []
    conn = sqlite3.connect(config.DB_PATH)
    rows = conn.execute(f"SELECT id, title FROM movies WHERE id IN ({','.join('?' * len(movie_ids))})",
                        movie_ids).fetchall()
    conn.close()
    return rows


@lru_cache(maxsize=1)
def _indian_rows() -> frozenset[int]:
    """Catalog rows of Indian-language titles, to rank them higher in suggestions."""
    ids = _catalog()[0]
    conn = sqlite3.connect(config.DB_PATH)
    indian = {mid for (mid,) in conn.execute(
        f"SELECT id FROM movies WHERE original_language IN ({','.join('?' * len(INDIAN_LANGUAGES))})",
        INDIAN_LANGUAGES)}
    conn.close()
    return frozenset(i for i, mid in enumerate(ids) if mid in indian)


@lru_cache(maxsize=1)
def _prefix_index() -> tuple[list[str], list[int]]:
    """Sorted keys for "starts with" lookups: each title, also without a leading "the"/"a",
    so "dark kn" finds The Dark Knight. ~2 lists of 100k short strings."""
    _, titles, *_ = _catalog()
    pairs = []
    for i, t in enumerate(titles):
        pairs.append((t, i))
        for article in ("the ", "a ", "an "):
            if t.startswith(article):
                pairs.append((t[len(article):], i))
    pairs.sort()
    return [k for k, _ in pairs], [i for _, i in pairs]


def suggest(text: str, limit: int = 6) -> list[int]:
    """Movie ids whose title starts with what was typed, best known first.
    Falls back to close spellings ("dangl" -> Dangal) when no title starts with it."""
    raw, text = text, normalize(text)
    if len(text) < 2:
        return []
    ids, titles, years, votes, _ = _catalog()
    keys, idx = _prefix_index()
    start = bisect.bisect_left(keys, text)
    found: set[int] = set()
    for k in range(start, len(keys)):
        if not keys[k].startswith(text):
            break
        found.add(idx[k])
    found = {i for i in found if votes[i] >= MIN_PREFIX_VOTES} or found
    # normalize() folds spellings ("shaw" -> "saw", "kaal" -> "kal") so Hindi titles match however
    # they're typed. For ranking, the title as actually written counts too: what was typed
    # should start the real title, ideally as a whole word.
    typed = plain(raw)
    ranked = sorted(found, key=lambda i: votes[i], reverse=True)[:SUGGEST_RERANK]
    written = dict(_conn_titles([ids[i] for i in ranked]))
    indian = _indian_rows()

    def weight(i):
        w = votes[i] * (INDIAN_BOOST if i in indian else 1)
        t = plain(written.get(ids[i], ""))
        starts = [t] + [t[len(a):] for a in ("the ", "a ", "an ") if t.startswith(a)]
        if any(k.startswith(typed) for k in starts):
            w *= TYPED_START_BOOST                       # "shaw" -> Shawshank, not Saw
            if any(k == typed or k.startswith(typed + " ") for k in starts):
                w *= WHOLE_WORD_BOOST                    # "kal" -> Kal Ho Naa Ho before Kalifornia
        return w

    ranked.sort(key=weight, reverse=True)
    # When some real titles start with exactly what was typed, show only those:
    # "shaw" lists Shawshank, not "Saw" (which only matches after spelling folding)
    exact = [i for i in ranked if weight(i) >= votes[i] * (INDIAN_BOOST if i in indian else 1) * TYPED_START_BOOST]
    rest = [] if exact else ranked
    ranked = exact
    # Typo fallback when few real titles start with the text: "dangl" -> Dangal, "sholey" -> Sholay
    if len(ranked) < 2 and len(text) >= SUGGEST_FUZZY_FROM:
        # Typo: compare with the start of each title, cut to the length typed (+1)
        starts = [t[:len(text) + 1] for t in titles]
        close = [(score, votes[i], i) for _, score, i in
                 process.extract(text, starts, scorer=fuzz.ratio, score_cutoff=SUGGEST_FUZZY_SCORE, limit=30)
                 if i not in found and votes[i] >= MIN_PREFIX_VOTES]
        ranked += [i for *_, i in sorted(close, reverse=True)[:3]]
    ranked += [i for i in rest if i not in ranked]   # spelling-folded matches last
    return [ids[i] for i in ranked[:limit]]
