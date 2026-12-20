"""The whole pipeline: rewrite the query -> find candidates -> LLM picks the best 5."""
import time

from app import cache, config

from app.filters import Filters, without_filter_words
from app.keywords import keyword_hits
from app.query_rewrite import rewrite
from app.rerank import rerank
from app.retrieval import get_movies, search_lock, search_many
from app.titles import lookup_titles, titles_in_query

CANDIDATES = 30
MAX_TITLE_HITS = 6
MAX_KEYWORD_HITS = 12   # keyword-tagged films added even when the embedding search missed them
KEYWORD_WEIGHT = 0.08   # score boost per matching keyword (at most 2 count)


def find_candidates(query: str, previous_query: str | None = None) -> tuple[list[dict], dict]:
    """Candidates for the LLM, plus debug info about how they were found."""
    full_query = f"{previous_query}. {query}" if previous_query else query
    t0 = time.perf_counter()
    rw = rewrite(full_query)
    t1 = time.perf_counter()
    with search_lock:    # one search at a time keeps memory flat; the LLM calls run in parallel
        candidates, debug = _search(full_query, rw)
    debug["seconds"] = {"rewrite_llm": round(t1 - t0, 2), "search": round(time.perf_counter() - t1, 2)}
    return candidates, debug


def _search(full_query: str, rw) -> tuple[list[dict], dict]:

    # 1. Embedding search with the user's words (minus "hindi movie", which the filters
    #    cover) and the rewritten description. A wide pool, so keyword boosts can reorder it.
    filters = rw.filters
    texts = [without_filter_words(full_query), rw.search_text]
    found = search_many(texts, top_k=100, filters=filters)
    if not found and not filters.is_empty():  # nothing passes the filters: search everything
        filters = Filters(genres=filters.genres)
        found = search_many(texts, top_k=100, filters=filters)

    # 2. Keyword matches: films TMDB tagged "video game" etc. are added and boosted, since
    #    one-idea queries often embed poorly ("villain came out of an action game").
    hits = keyword_hits(rw.keywords, filters)
    in_found = {m["id"] for m in found}
    kw_extra = get_movies([i for i in hits if i not in in_found], full_query, filters.genres)
    for m in found + kw_extra:
        m["score"] = round(m["score"] + KEYWORD_WEIGHT * min(hits.get(m["id"], 0), 2), 4)
    kw_extra = sorted(kw_extra, key=lambda m: m["score"], reverse=True)[:MAX_KEYWORD_HITS]
    found = sorted(found + kw_extra, key=lambda m: m["score"], reverse=True)

    # 3. Title matches: names in the query ("prince ashoka") and titles the LLM suggested.
    #    Only movies that exist in the database can come back.
    title_ids = list(dict.fromkeys(titles_in_query(full_query) + lookup_titles(rw.titles)))[:MAX_TITLE_HITS]
    in_found = {m["id"] for m in found}
    extra = get_movies([i for i in title_ids if i not in in_found], full_query, filters.genres)

    # Title matches always reach the LLM, but are ranked by score like everything else:
    # one-word titles ("Chemistry", "Wrestlers") match by accident more often than not.
    candidates = sorted(found[:CANDIDATES - len(extra)] + extra, key=lambda m: m["score"], reverse=True)
    debug = {"search_text": rw.search_text, "suggested_titles": rw.titles, "keywords": rw.keywords, "filters": filters.describe(),
             "title_matches": [m["title"] for m in extra]}
    return candidates, debug


def recommend(query: str, previous_query: str | None = None) -> dict:
    """Same request again (ignoring case and spacing) is answered from the disk cache:
    instant, and no LLM calls. Only answers where the LLM worked are kept."""
    key = "answer:" + " ".join(query.lower().split()) + "|" + " ".join((previous_query or "").lower().split())
    saved = cache.get(key)
    if saved is not None:
        return {**saved, "cached": True}
    result = _recommend(query, previous_query)
    if result["llm_used"]:            # don't keep fallback answers: retry the LLM next time
        cache.put(key, result, config.ANSWER_CACHE_DAYS * 86400)
    return result


def _recommend(query: str, previous_query: str | None = None) -> dict:
    candidates, debug = find_candidates(query, previous_query)
    t = time.perf_counter()
    result = rerank(query, candidates, previous_query)
    debug["seconds"]["pick_llm"] = round(time.perf_counter() - t, 2)
    return {**result, "debug": debug}
