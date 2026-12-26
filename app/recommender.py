"""The whole pipeline: rewrite the query -> find candidates -> LLM picks the best 5."""
import time

from app import cache, config

from app.filters import LANGUAGE_WORDS, Filters, genres_in_text, media_type_in_text, without_filter_words
from app.like_but import LikeBut, parse as parse_like
from app.embeddings import embed_query
from app.plots import best_passage, passage_matches, plot_hits
from app.providers import keep_on_services
from app.keywords import keyword_hits
from app.query_rewrite import identify, rewrite
from app.remakes import related, relation_note, remake_query_title
from app.rerank import rerank
from app.retrieval import blended_score, get_movies, search_lock, search_many, similar_to, steer
from app.titles import exact_title, lookup_titles, titles_in_query

CANDIDATES = 30
SERVICE_POOL = 100       # with an apps filter, check this many matches for the ones on those apps
MAX_TITLE_HITS = 6
MAX_KEYWORD_HITS = 12   # keyword-tagged films added even when the embedding search missed them
KEYWORD_WEIGHT = 0.08   # score boost per matching keyword (at most 2 count)
PLOT_POOL = 300            # keyword plot matches looked at (their passages are compared too)
PLOT_SLOTS = 8             # best plot matches that always reach the LLM, with their passage
PLOT_WORDS_WEIGHT = 0.05   # extra for rare words shared with the full plot (BM25, 0-1)
WORDS_ONLY_CLOSENESS = 0.6 # stands in for passage similarity when a title has no passage vectors
GUESS_NOTE = "The query step named this as a film that may be the one described"
TOP_SIMILAR = 5         # titles shown under "More like ..." after a title search
SIMILAR_BACKUPS = 5     # more of them, kept for the "Not this" button
REMAKE_BOOST = 0.3      # "Laal Singh Chaddha but English": X's remakes/original go to the top


def find_candidates(query: str, previous_query: str | None = None,
                    services: list[str] | None = None) -> tuple[list[dict], dict]:
    """Candidates for the LLM, plus debug info about how they were found."""
    full_query = f"{previous_query}. {query}" if previous_query else query
    t0 = time.perf_counter()
    rw = rewrite(full_query)
    identified, tried = [], False
    if rw.remembering and not rw.titles:   # "the movie where...": the small model can't name it,
        identified = rw.titles = identify(full_query)   # so the bigger one tries from memory
        tried = True
    like = parse_like(query) if not previous_query else None
    t1 = time.perf_counter()
    with search_lock:    # one search at a time keeps memory flat; the LLM calls run in parallel
        candidates, debug = _search(full_query, rw, SERVICE_POOL if services else CANDIDATES, like)
    t2 = time.perf_counter()
    if services:   # outside the lock: these are TMDB lookups (cached for a day)
        candidates = keep_on_services(candidates, services, CANDIDATES)
        debug["services"] = services
    debug["seconds"] = {"rewrite_llm": round(t1 - t0, 2), "search": round(t2 - t1, 2)}
    if tried:
        debug["identified_early"] = identified
    if services:
        debug["seconds"]["apps_check"] = round(time.perf_counter() - t2, 2)
    return candidates, debug


INDIAN_WORDS = {"indian", "desi", "bollywood", "india", "mumbai", "bombay", "delhi", "bangalore", "bengaluru",
                "kolkata", "chennai", "hyderabad", "pune", "goa"}
# In a twist, nationality words do mean a language: "like Laal Singh Chaddha but English"
TWIST_LANGUAGES = {"english": "en", "hollywood": "en", "american": "en", "british": "en",
                   "korean": "ko", "japanese": "ja", "spanish": "es", "french": "fr", "german": "de",
                   "italian": "it", "chinese": "zh", "turkish": "tr", "hindi": "hi", "tamil": "ta",
                   "telugu": "te", "malayalam": "ml", "kannada": "kn", "marathi": "mr", "bengali": "bn"}
INDIAN_LANGUAGES = ["hi", "ta", "te", "ml", "kn", "mr", "bn", "pa"]


def _like_filters(filters: Filters, like: LikeBut) -> Filters:
    """"Like Money Heist but Indian": Indian languages; otherwise the same format as X
    (a show stays a show) unless the twist says "movie" or "series"."""
    words = set(like.twist.lower().split())
    update = {}
    if words & INDIAN_WORDS and not filters.languages:
        update["languages"] = INDIAN_LANGUAGES
    elif words & set(TWIST_LANGUAGES) and not filters.languages:   # "but english"
        update["languages"] = [TWIST_LANGUAGES[w] for w in words if w in TWIST_LANGUAGES]
    if not filters.media_type:
        x = get_movies([like.movie_id], like.twist or "x")
        update["media_type"] = media_type_in_text(like.twist) or (x[0]["media_type"] if x else None)
    if not filters.genres and genres_in_text(like.twist):
        update["genres"] = genres_in_text(like.twist)
    return filters.model_copy(update=update)


LIKE_LANGUAGE_WEIGHT = 0.06   # "like 3 Idiots ...": same language as X, unless the twist sets one
LIKE_GENRE_WEIGHT = 0.02      # ... and per genre shared with X (at most 2)


def _like_boost(candidates: list[dict], like: LikeBut, filters: Filters) -> list[dict]:
    x = get_movies([like.movie_id], like.twist or "x")
    if not x:
        return candidates
    lang, genres = x[0]["language"], set(x[0]["genres"])
    for m in candidates:
        m["score"] = round(m["score"] + LIKE_LANGUAGE_WEIGHT * (not filters.languages and m["language"] == lang)
                           + LIKE_GENRE_WEIGHT * min(len(genres & set(m["genres"])), 2), 4)
    return sorted(candidates, key=lambda m: m["score"], reverse=True)


def _with_remakes(candidates: list[dict], like: LikeBut, filters: Filters, size: int) -> list[dict]:
    """X's remakes and original that fit the filters go on top, noted for the LLM
    ("English remake of ..."), so "Laal Singh Chaddha but English" finds Forrest Gump."""
    x = get_movies([like.movie_id], like.twist or "x")
    linked = _linked(x[0]) if x else []
    fits = lambda m: (not filters.languages or m["language"] in filters.languages) and \
        (not filters.media_type or m["media_type"] == filters.media_type)
    by_id = {m["id"]: m for m in candidates}
    for m in linked:
        if fits(m):
            base = by_id.get(m["id"], m)
            by_id[m["id"]] = {**base, "note": m["reason"], "score": round(base["score"] + REMAKE_BOOST, 4)}
    return sorted(by_id.values(), key=lambda m: m["score"], reverse=True)[:size]


def _search(full_query: str, rw, size: int = CANDIDATES, like: LikeBut | None = None) -> tuple[list[dict], dict]:

    # 1. Embedding search with the user's words (minus "hindi movie", which the filters
    #    cover) and the rewritten description. A wide pool, so keyword boosts can reorder it.
    #    "Like X but Y" also searches from a point between X's vector and Y's meaning.
    filters = _like_filters(rw.filters, like) if like else rw.filters
    # With "like X", the LLM's description is used only if the rewrite worked: the raw
    # words ("like 3 idiots with a sad ending") would pull toward any sad film.
    texts = ([without_filter_words(full_query), rw.search_text] if not like
             else [rw.search_text] if rw.search_text != full_query else [])
    twist = without_filter_words(like.twist) if like and like.twist else ""
    if like and set(twist.lower().split()) <= INDIAN_WORDS | set(LANGUAGE_WORDS) | set(TWIST_LANGUAGES):
        twist = ""     # "but Indian" / "but Hindi" is only a filter: keep X's story as it is
    vectors = [v for v in [steer(like.movie_id, twist)] if v is not None] if like else None
    pool = max(100, size)
    clock = [time.perf_counter()]   # step timings, shown in debug: the small server is slow, so it's worth knowing where
    found = search_many(texts, top_k=pool, filters=filters, query_vectors=vectors)
    if not found and not filters.is_empty():  # nothing passes the filters: search everything
        filters = Filters(genres=filters.genres)
        found = search_many(texts, top_k=pool, filters=filters, query_vectors=vectors)

    # 2. Keyword matches: films TMDB tagged "video game" etc. are added and boosted, since
    #    one-idea queries often embed poorly ("villain came out of an action game").
    clock.append(time.perf_counter())
    hits = keyword_hits(rw.keywords, filters)
    in_found = {m["id"] for m in found}
    kw_extra = get_movies([i for i in hits if i not in in_found], full_query, filters.genres)
    for m in found + kw_extra:
        m["score"] = round(m["score"] + KEYWORD_WEIGHT * min(hits.get(m["id"], 0), 2), 4)
    kw_extra = sorted(kw_extra, key=lambda m: m["score"], reverse=True)[:MAX_KEYWORD_HITS]
    found = sorted(found + kw_extra, key=lambda m: m["score"], reverse=True)

    # 3. Plot matches. TMDB's 2-3 sentence overview usually leaves out the scene the user
    #    remembers; the full Wikipedia plot often has it. Two signals: rare shared words over
    #    all plots (keyword search), and for the films in play, the plot passage closest in
    #    meaning to the request. They are ranked like the main search (with the popularity
    #    boost: people remember well-known films), and the best few always reach the LLM with
    #    their passage, which it uses to judge whether the scene fits.
    clock.append(time.perf_counter())
    words = plot_hits(f"{full_query} {' '.join(rw.keywords)}", filters, limit=PLOT_POOL)
    by_id = {m["id"]: m for m in found}
    by_id.update({m["id"]: m for m in get_movies([i for i in words if i not in by_id], full_query, filters.genres)})
    clock.append(time.perf_counter())
    query_vectors = [embed_query(t)[0] for t in dict.fromkeys(t for t in texts if t)]
    meaning = passage_matches(query_vectors, list(by_id))
    clock.append(time.perf_counter())
    plot_rank = {}
    for i, m in by_id.items():
        if i in meaning or i in words:
            # Titles without passage vectors (less known ones) rank by their shared words alone
            closeness = meaning[i][0] if i in meaning else WORDS_ONLY_CLOSENESS * words[i]
            plot_rank[i] = blended_score(closeness, m["vote_count"], m["rating"]) + PLOT_WORDS_WEIGHT * words.get(i, 0)
    for i, r in plot_rank.items():   # a film scores by its summary or its plot, whichever fits better
        by_id[i]["score"] = round(max(by_id[i]["score"], r), 4)
    found.sort(key=lambda m: m["score"], reverse=True)
    plot_picks = [by_id[i] for i in sorted(plot_rank, key=plot_rank.get, reverse=True)[:PLOT_SLOTS]]

    # 4. Title matches: names in the query ("prince ashoka") and titles the LLM suggested.
    #    Only movies that exist in the database can come back.
    title_ids = list(dict.fromkeys(titles_in_query(full_query) + lookup_titles(rw.titles)))[:MAX_TITLE_HITS]
    in_found = {m["id"] for m in found}
    extra = get_movies([i for i in title_ids if i not in in_found], full_query, filters.genres)

    # Title matches always reach the LLM, but are ranked by score like everything else:
    # one-word titles ("Chemistry", "Wrestlers") match by accident more often than not.
    # The best plot matches are kept too, so the LLM can read their passages.
    sure = extra + [m for m in plot_picks if m["id"] not in {e["id"] for e in extra}]
    rest = [m for m in found if m["id"] not in {e["id"] for e in sure}]
    candidates = sorted(rest[:size - len(sure)] + sure, key=lambda m: m["score"], reverse=True)
    # The LLM's own guesses ("the movie where...") are flagged for the picking step, because
    # short overviews often leave out the very scene the user remembers.
    guessed = set(lookup_titles(rw.titles)) - set(titles_in_query(full_query))
    candidates = [{**m, "note": m.get("note") or GUESS_NOTE} if m["id"] in guessed else m for m in candidates]
    # The best plot matches carry the passage that matched, so the picking LLM can judge the scene
    shown = {m["id"] for m in plot_picks}
    candidates = [{**m, "passage": meaning[m["id"]][1] if m["id"] in meaning else best_passage(m["id"], full_query)}
                  if m["id"] in shown else m for m in candidates]
    if like:   # X itself is not an answer to "like X"; X's language and genres rank higher
        candidates = _like_boost([m for m in candidates if m["id"] != like.movie_id], like, filters)
        candidates = _with_remakes(candidates, like, filters, size)
    debug = {"search_text": rw.search_text, "suggested_titles": rw.titles, "keywords": rw.keywords, "filters": filters.describe(),
             "title_matches": [m["title"] for m in extra],
             "plot_matches": [m["title"] for m in candidates if m.get("passage")]}
    clock.append(time.perf_counter())
    debug["steps"] = dict(zip(["embedding_search", "keywords", "plot_words", "plot_passages", "titles_and_rest"],
                              (round(b - a, 2) for a, b in zip(clock, clock[1:]))))
    if like:
        debug["like"] = {"id": like.movie_id, "twist": like.twist}
    return candidates, debug


def title_result(query: str, services: list[str] | None = None) -> dict | None:
    """When the query is just a title ("kal ho na ho"), show that title first, then the
    closest titles in story and feel. Instant and uses no LLM call."""
    ids = exact_title(query)
    if not ids:
        return None
    t = time.perf_counter()
    found = {m["id"]: m for m in get_movies(ids, query)}
    matches = [{**found[i], "match": "title", "reason": None} for i in ids if i in found]
    if not matches:
        return None
    # Same-name versions that are remakes of each other say so (Drishyam 2015 <- Drishyam 2013)
    notes = {m["id"]: (m["reason"], m["relation"]) for m in _linked(matches[0])}
    for m in matches[1:]:
        m["reason"], m["relation"] = notes.get(m["id"], (None, None))
    # The title itself always shows (it was asked for by name); "More like" respects the apps filter
    wanted = TOP_SIMILAR + SIMILAR_BACKUPS
    linked = _linked(matches[0], exclude={m["id"] for m in matches})   # its remakes and original first
    similar = similar_to(matches[0]["id"], top_k=SERVICE_POOL // 2 if services else wanted,
                         exclude={m["id"] for m in matches} | {m["id"] for m in linked})
    similar = keep_on_services(linked + [{**m, "match": "similar", "reason": None} for m in similar],
                               services or [], wanted)
    movies = matches + similar[:TOP_SIMILAR]
    debug = {"title_matches": [m["title"] for m in matches], "seconds": {"search": round(time.perf_counter() - t, 2)}}
    return {"movies": movies, "backups": similar[TOP_SIMILAR:], "llm_used": False, "error": None,
            "title_search": True, "debug": debug}


def _linked(movie: dict, exclude: set[int] | None = None) -> list[dict]:
    """The title's original and remakes, as "More like" cards that say how they're linked."""
    links = [(i, kind, via) for i, kind, via in related(movie["id"]) if i not in (exclude or set())]
    if not links:
        return []
    found = {m["id"]: m for m in get_movies(list({i for i, _, _ in links} | {v for _, _, v in links}), movie["title"])}
    found[movie["id"]] = movie
    return [{**found[i], "match": "similar", "relation": kind, "reason": relation_note(found[i], kind, found[via])}
            for i, kind, via in links if i in found and via in found]


def recommend(query: str, previous_query: str | None = None, services: list[str] | None = None) -> dict:
    if not previous_query:          # a follow-up ("but funnier") is never a title search
        named = remake_query_title(query)      # "remakes of drishyam", "kabir singh original"
        result = (named and title_result(named, services)) or title_result(query, services)
        if result:
            return result
    return _cached_recommend(query, previous_query, services or [])


def _cached_recommend(query: str, previous_query: str | None, services: list[str]) -> dict:
    """Same request again (ignoring case and spacing) is answered from the disk cache:
    instant, and no LLM calls. Only answers where the LLM worked are kept."""
    key = ("answer:" + " ".join(query.lower().split()) + "|" + " ".join((previous_query or "").lower().split())
           + ("|apps:" + ",".join(sorted(services)) if services else ""))
    saved = cache.get(key)
    if saved is not None:
        return {**saved, "cached": True}
    result = _recommend(query, previous_query, services)
    if result["llm_used"] and result["movies"]:   # don't keep fallbacks or empty answers
        cache.put(key, result, config.ANSWER_CACHE_DAYS * 86400)
    return result


def _recommend(query: str, previous_query: str | None = None, services: list[str] | None = None) -> dict:
    candidates, debug = find_candidates(query, previous_query, services)
    t = time.perf_counter()
    result = rerank(query, candidates, previous_query)
    debug["seconds"]["pick_llm"] = round(time.perf_counter() - t, 2)
    # "The movie where a man is hit by a train...": the scene is often not in any summary we
    # store. If nothing fit and step 1 named no film, ask the bigger model once to recall it.
    if (result["llm_used"] and not any(m.get("match") == "strong" for m in result["movies"])
            and not debug.get("suggested_titles") and "like" not in debug
            and "identified_early" not in debug):
        guesses = identify(f"{previous_query}. {query}" if previous_query else query)
        ids = set(lookup_titles(guesses))
        known = {m["id"] for m in candidates}
        extra = get_movies([i for i in ids if i not in known], query)
        if services:
            extra = keep_on_services(extra, services, len(extra))
        noted = [{**m, "note": GUESS_NOTE} if m["id"] in ids else m for m in extra + candidates]
        debug["identified"] = [m["title"] for m in noted if m["id"] in ids]
        if debug["identified"]:
            result = rerank(query, noted[:CANDIDATES], previous_query)
    if "like" in debug:   # shown as "Like Dangal, but cricket" above the picks
        x = get_movies([debug["like"]["id"]], query)
        if x:
            result["like"] = {"title": x[0]["title"], "year": x[0]["year"], "twist": debug["like"]["twist"]}
    return {**result, "debug": debug}
