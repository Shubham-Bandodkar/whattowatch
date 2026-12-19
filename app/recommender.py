"""The whole pipeline: rewrite the query -> find candidates -> LLM picks the best 5."""
from app.filters import Filters
from app.query_rewrite import rewrite
from app.rerank import rerank
from app.retrieval import get_movies, search_many
from app.titles import lookup_titles, titles_in_query

CANDIDATES = 30
MAX_TITLE_HITS = 6


def find_candidates(query: str, previous_query: str | None = None) -> tuple[list[dict], dict]:
    """Candidates for the LLM, plus debug info about how they were found."""
    full_query = f"{previous_query}. {query}" if previous_query else query
    rw = rewrite(full_query)

    # 1. Embedding search with both the user's words and the rewritten description
    filters = rw.filters
    found = search_many([full_query, rw.search_text], top_k=CANDIDATES, filters=filters)
    if not found and not filters.is_empty():  # nothing passes the filters: search everything
        filters = Filters(genres=filters.genres)
        found = search_many([full_query, rw.search_text], top_k=CANDIDATES, filters=filters)

    # 2. Title matches: names in the query ("prince ashoka") and titles the LLM suggested.
    #    Only movies that exist in the database can come back.
    title_ids = list(dict.fromkeys(titles_in_query(full_query) + lookup_titles(rw.titles)))[:MAX_TITLE_HITS]
    in_found = {m["id"] for m in found}
    extra = get_movies([i for i in title_ids if i not in in_found], full_query, filters.genres)

    # Title matches always reach the LLM, but are ranked by score like everything else:
    # one-word titles ("Chemistry", "Wrestlers") match by accident more often than not.
    candidates = sorted(found[:CANDIDATES - len(extra)] + extra, key=lambda m: m["score"], reverse=True)
    debug = {"search_text": rw.search_text, "suggested_titles": rw.titles, "filters": filters.describe(),
             "title_matches": [m["title"] for m in extra]}
    return candidates, debug


def recommend(query: str, previous_query: str | None = None) -> dict:
    candidates, debug = find_candidates(query, previous_query)
    return {**rerank(query, candidates, previous_query), "debug": debug}
