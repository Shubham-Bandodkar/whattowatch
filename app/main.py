"""FastAPI app: the web page, search, recommendations and streaming platforms.

Phase 6 protections: per-visitor rate limits (app/guard.py), a site-wide daily LLM budget,
a disk cache for answers and streaming platforms (app/cache.py), input checks and JSON errors.
"""
import logging
import sqlite3
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from app import cache, config
from app.guard import ai_limiter, client_ip, llm_calls_today, search_limiter, suggest_limiter
from app.keywords import multiword_keywords
from app.recommender import SERVICE_POOL, recommend
from app.retrieval import load_index, release_memory, search
from app.surprise import MOODS, surprise
from app.providers import keep_on_services, parse_services, providers, trailer
from app.tmdb import TMDBError
from app.titles import exact_title, suggest, titles_in_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("whattowatch")

app = FastAPI(title="Plotline")
STATIC = config.ROOT / "app" / "static"


@app.on_event("startup")
def warm_up():
    load_index()
    search("warm up", top_k=1)  # loads the embedding model so the first real search is fast
    titles_in_query("warm up")   # builds the title-matching catalog (~2 s) before the first visitor
    multiword_keywords()         # and the TMDB keyword list (~1 s)
    exact_title("warm up")       # and the short titles used for direct title searches
    suggest("warm up")           # and the "starts with" index for search-box suggestions


@app.middleware("http")
async def free_memory_after_request(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/api/recommend", "/api/search")):
        release_memory()   # keeps memory flat under Render's 512 MB free limit
    return response


@app.exception_handler(Exception)
def unexpected_error(request: Request, exc: Exception):
    """Anything we didn't plan for: log it in full, show the visitor a short message."""
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong on our side. Please try again."}, status_code=500)


def _clean_query(q: str) -> str:
    q = " ".join(q.split())
    if len(q) < 3:
        raise HTTPException(422, "Describe what you want to watch in a few more words.")
    if len(q) > config.MAX_QUERY_LENGTH:
        raise HTTPException(422, f"That's a bit long. Please keep it under {config.MAX_QUERY_LENGTH} characters.")
    return q


@app.get("/api/health")
def health():
    """For Render's health check, and a quick look at today's usage."""
    _, ids = load_index()
    return {"ok": True, "titles": int(len(ids)), "llm_calls_today": llm_calls_today(),
            "llm_daily_cap": config.LLM_DAILY_CAP, "cached_entries": cache.size()}


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


# Browser tab, iPhone home screen, large icon; /favicon.ico for browsers that ask for it anyway
ICONS = {"icon.svg": "icon.svg", "icon-180.png": "icon-180.png", "icon-512.png": "icon-512.png",
         "favicon.ico": "icon-180.png", "og-image.jpg": "og-image.jpg"}   # og-image: link preview picture


@app.get("/{name}")
def icon(name: str):
    if name not in ICONS:
        raise HTTPException(404)
    return FileResponse(STATIC / ICONS[name], headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/search")
def api_search(request: Request, q: str = Query(..., max_length=1000), k: int = Query(30, ge=1, le=50),
               services: str | None = Query(None, max_length=200)):
    """Browse 30: embedding search only, no LLM. services: only titles on these apps."""
    q = _clean_query(q)          # checked first, so a typo doesn't use up a visitor's limit
    search_limiter.check(client_ip(request))
    apps = parse_services(services)
    try:
        if apps:
            return {"query": q, "results": keep_on_services(search(q, top_k=SERVICE_POOL), apps, k)}
        return {"query": q, "results": search(q, top_k=k)}
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")


@app.get("/api/recommend")
def api_recommend(request: Request, q: str = Query(..., max_length=1000),
                  previous: str | None = Query(None, max_length=1000),
                  services: str | None = Query(None, max_length=200)):
    """Full pipeline: the best picks with a reason each. Rate limited per visitor.
    services: the visitor's apps ("netflix,prime"); only titles streaming there come back."""
    q = _clean_query(q)
    ai_limiter.check(client_ip(request))
    previous = " ".join(previous.split())[:config.MAX_QUERY_LENGTH] if previous else None
    try:
        result = recommend(q, previous, parse_services(services))
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")
    if result.get("error"):
        log.warning("AI picks fell back to search order for %r: %s", q, result["error"])
    return {"query": q, **result}


@app.get("/api/providers")
def api_providers(id: int = Query(..., ge=1), type: Literal["movie", "tv"] = "movie",
                  country: str = Query(config.DEFAULT_COUNTRY, pattern=r"^[A-Z]{2}$")):
    """Where to watch one title (TMDB watch providers, data by JustWatch)."""
    try:
        return providers(id, type, country)
    except TMDBError as e:
        log.warning("TMDB providers failed for %s %s: %s", type, id, e)
        raise HTTPException(502, "Streaming info is unavailable right now.")


@app.get("/api/trailer")
def api_trailer(id: int = Query(..., ge=1), type: Literal["movie", "tv"] = "movie"):
    """The title's YouTube trailer id from TMDB, or {"key": null} when it has none."""
    try:
        return trailer(id, type)
    except TMDBError as e:
        log.warning("TMDB trailer failed for %s %s: %s", type, id, e)
        raise HTTPException(502, "Trailer info is unavailable right now.")


@app.get("/api/surprise")
def api_surprise(request: Request, mood: str = Query(..., max_length=20),
                 type: Literal["any", "movie", "tv"] = "any",
                 lang: str = Query("any", pattern=r"^(any|[a-z]{2})$"),
                 services: str | None = Query(None, max_length=200),
                 exclude: str | None = Query(None, max_length=2000)):
    """One random well-rated title for a mood. No LLM, so it uses the cheaper search limit."""
    if mood not in MOODS:
        raise HTTPException(422, "Pick one of the moods.")
    search_limiter.check(client_ip(request))
    seen = [int(x) for x in (exclude or "").split(",") if x.strip().lstrip("-").isdigit()][-50:]
    movie = surprise(mood, type, lang, parse_services(services), seen)
    return {"mood": MOODS[mood][0], "movie": movie}


@app.get("/api/suggest")
def api_suggest(request: Request, q: str = Query(..., max_length=100)):
    """Titles starting with what's typed in the search box (no LLM, a few ms)."""
    suggest_limiter.check(client_ip(request))
    ids = suggest(q)
    if not ids:
        return {"results": []}
    conn = sqlite3.connect(config.DB_PATH)
    rows = {r[0]: r for r in conn.execute(
        f"SELECT id, title, year, media_type, poster_path, rating, vote_count FROM movies WHERE id IN ({','.join('?' * len(ids))})", ids)}
    conn.close()
    return {"results": [{"id": i, "tmdb_id": abs(i), "title": rows[i][1], "year": rows[i][2], "media_type": rows[i][3],
                         "poster_path": rows[i][4], "rating": rows[i][5], "vote_count": rows[i][6]} for i in ids if i in rows]}
