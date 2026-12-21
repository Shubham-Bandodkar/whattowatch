"""Search inside full plot summaries from Wikipedia (data/plots.db).

TMDB overviews are 2-3 sentences, so a remembered scene ("escapes prison through a sewer
pipe") usually isn't in them. Wikipedia's plot sections are 400-700 words and often are.
This is plain keyword search (SQLite FTS5, BM25 ranking): cheap on the small server, and
the same words always give the same films. The matching passage is shown to the picking
LLM, which judges whether the scene really fits.

Built by: python -m scripts.import_plots (downloads, then builds the search index)
"""
import lzma
import re
import shutil
import sqlite3
from functools import lru_cache

import numpy as np

from app import config
from app.filters import Filters

MAX_TERMS = 14
PASSAGE_SENTENCES = 3
STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each else ever few for from
further get gets getting got had has have having he her here hers herself him himself his how i
if in into is it its itself just like me more most movie movies my myself film films no nor not
now of off on once one only or other our ours out over own same she should show series so some
someone something such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why
will with would you your yours remember where whose kind thing things guy girl lot see watch
""".split())


def available() -> bool:
    return config.PLOTS_PATH.exists()


def query_terms(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z']+", text.lower())
    terms = [w.strip("'") for w in words if len(w) >= 3 and w not in STOPWORDS]
    return list(dict.fromkeys(terms))[:MAX_TERMS]


@lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{config.PLOTS_PATH}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("ATTACH DATABASE ? AS m", (f"file:{config.DB_PATH}?mode=ro",))
    return conn


def plot_hits(text: str, filters: Filters | None, limit: int = 40) -> dict[int, float]:
    """id -> match strength in (0, 1], best first, for titles whose plot shares rare words
    with the request (BM25: "sewer", "pipe" count far more than "man" or "prison")."""
    terms = query_terms(text)
    if not available() or len(terms) < 2:
        return {}
    where, params = filters.sql() if filters and not filters.is_empty() else ("1", [])
    match = " OR ".join(f'"{t}"' for t in terms)
    rows = _conn().execute(
        f"SELECT f.rowid, bm25(plot_fts) AS s FROM plot_fts f JOIN m.movies ON movies.id = f.rowid "
        f"WHERE plot_fts MATCH ? AND ({where}) ORDER BY s LIMIT ?",
        [match] + params + [limit]).fetchall()
    if not rows:
        return {}
    best = rows[0][1]   # BM25 here is negative: lower is better
    return {mid: round(s / best, 3) for mid, s in rows}


def plot_text(movie_id: int) -> str:
    if not available():
        return ""
    row = _conn().execute("SELECT plot FROM plots WHERE id = ?", (movie_id,)).fetchone()
    return row[0] if row else ""


def passages(plot: str) -> list[str]:
    """The plot cut into passages of a few sentences (the units scripts/embed_passages.py embeds)."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", plot) if s]
    return [" ".join(sentences[i:i + PASSAGE_SENTENCES])
            for i in range(0, len(sentences), PASSAGE_SENTENCES)] or [plot]


def best_passage(movie_id: int, text: str, max_chars: int = 400) -> str:
    """The few sentences of the plot that share the most words with the request."""
    plot = plot_text(movie_id)
    if not plot:
        return ""
    stems = {t[:5] for t in query_terms(text)}
    sentences = re.split(r"(?<=[.!?])\s+", plot)
    best, best_score = "", -1
    for i in range(len(sentences)):
        window = " ".join(sentences[i:i + PASSAGE_SENTENCES])
        words = {w[:5] for w in re.findall(r"[a-z]+", window.lower())}
        score = len(stems & words)
        if score > best_score:
            best, best_score = window, score
    return best if len(best) <= max_chars else best[:max_chars].rsplit(" ", 1)[0] + "…"


@lru_cache(maxsize=1)
def _passage_index() -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    vectors = np.load(config.PASSAGE_VECTORS_PATH, mmap_mode="r")   # read from disk, not RAM
    rows = np.load(config.PASSAGE_INDEX_PATH)
    return vectors, {int(m): (int(start), int(n)) for m, start, n in rows}


def passage_matches(query_vectors: list[np.ndarray], movie_ids: list[int]) -> dict[int, tuple[float, str]]:
    """id -> (similarity, passage) of each film's plot passage closest in meaning to the request.

    Only the given films (the search's candidates) are compared, about 4,000 passages, so it
    takes milliseconds even on the small server."""
    if not available() or not config.PASSAGE_VECTORS_PATH.exists() or not query_vectors:
        return {}
    vectors, index = _passage_index()
    q = np.stack(query_vectors).astype("float32")
    out = {}
    for mid in dict.fromkeys(movie_ids):
        if mid not in index:
            continue
        start, n = index[mid]
        sims = (np.asarray(vectors[start:start + n], dtype="float32") / 127) @ q.T
        k, _ = np.unravel_index(int(np.argmax(sims)), sims.shape)
        out[mid] = (float(sims.max()), k)
    # The passage text comes from the same split the vectors were made from
    found = {}
    for mid, (s, k) in out.items():
        parts = passages(plot_text(mid))
        if k < len(parts):   # a plot changed after its vectors were made: skip it until re-embedded
            found[mid] = (s, parts[k])
    return found


def build_fts(db: sqlite3.Connection) -> None:
    """The keyword index over the plots. Contentless (the text stays in the plots table); it
    keeps word counts, which BM25 ranking needs. Built after download and in the Docker build,
    so the index itself never goes into git."""
    db.execute("DROP TABLE IF EXISTS plot_fts")
    db.execute("CREATE VIRTUAL TABLE plot_fts USING fts5(plot, content='', tokenize='porter unicode61')")
    db.execute("INSERT INTO plot_fts(rowid, plot) SELECT id, plot FROM plots")
    db.commit()


def unpack() -> None:
    """Docker build step: data/plots.db.xz (how it ships in git) -> data/plots.db with its index."""
    packed = config.PLOTS_PATH.with_name(config.PLOTS_PATH.name + ".xz")
    if not packed.exists():
        return
    with lzma.open(packed) as src, open(config.PLOTS_PATH, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)
    packed.unlink()
    with sqlite3.connect(config.PLOTS_PATH) as db:
        build_fts(db)
        db.execute("VACUUM")
