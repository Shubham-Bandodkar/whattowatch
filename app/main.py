"""FastAPI app: the web page, search, recommendations and streaming platforms.

Phase 6 protections: per-visitor rate limits (app/guard.py), a site-wide daily LLM budget,
a disk cache for answers and streaming platforms (app/cache.py), input checks and JSON errors.
"""
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from app import cache, config
from app.guard import ai_limiter, client_ip, llm_calls_today, search_limiter
from app.keywords import multiword_keywords
from app.recommender import recommend
from app.retrieval import load_index, release_memory, search
from app.tmdb import TMDB, TMDBError
from app.titles import exact_title, titles_in_query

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


@app.get("/api/search")
def api_search(request: Request, q: str = Query(..., max_length=1000), k: int = Query(30, ge=1, le=50)):
    """Browse 30: embedding search only, no LLM."""
    q = _clean_query(q)          # checked first, so a typo doesn't use up a visitor's limit
    search_limiter.check(client_ip(request))
    try:
        return {"query": q, "results": search(q, top_k=k)}
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")


@app.get("/api/recommend")
def api_recommend(request: Request, q: str = Query(..., max_length=1000),
                  previous: str | None = Query(None, max_length=1000)):
    """Full pipeline: the best picks with a reason each. Rate limited per visitor."""
    q = _clean_query(q)
    ai_limiter.check(client_ip(request))
    previous = " ".join(previous.split())[:config.MAX_QUERY_LENGTH] if previous else None
    try:
        result = recommend(q, previous)
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")
    if result.get("error"):
        log.warning("AI picks fell back to search order for %r: %s", q, result["error"])
    return {"query": q, **result}


_tmdb: TMDB | None = None


def _tmdb_client() -> TMDB:
    global _tmdb
    if _tmdb is None:
        _tmdb = TMDB()  # raises TMDBError when TMDB_API_KEY is missing
    return _tmdb


def _provider_list(region: dict, *keys: str) -> list[dict]:
    seen, out = set(), []
    for key in keys:
        for p in sorted(region.get(key) or [], key=lambda p: p.get("display_priority", 999)):
            if p["provider_name"] not in seen:
                seen.add(p["provider_name"])
                out.append({"name": p["provider_name"], "logo": p.get("logo_path")})
    return out


def _providers(tmdb_id: int, media_type: str, country: str) -> dict:
    """Where to watch one title. Saved on disk for a day: platforms change rarely."""
    key = f"providers:{media_type}:{tmdb_id}:{country}"
    saved = cache.get(key)
    if saved is not None:
        return saved
    # 2 tries, not 5: a visitor is waiting, and the page simply shows no platforms on failure
    data = _tmdb_client().get(f"/{media_type}/{tmdb_id}/watch/providers", max_retries=2) or {}
    region = (data.get("results") or {}).get(country) or {}
    result = {"country": country, "link": region.get("link"),
              "stream": _provider_list(region, "flatrate", "free", "ads"),
              "rent": _provider_list(region, "rent"), "buy": _provider_list(region, "buy")}
    cache.put(key, result, config.PROVIDER_CACHE_HOURS * 3600)
    return result


@app.get("/api/providers")
def api_providers(id: int = Query(..., ge=1), type: Literal["movie", "tv"] = "movie",
                  country: str = Query(config.DEFAULT_COUNTRY, pattern=r"^[A-Z]{2}$")):
    """Where to watch one title (TMDB watch providers, data by JustWatch)."""
    try:
        return _providers(id, type, country)
    except TMDBError as e:
        log.warning("TMDB providers failed for %s %s: %s", type, id, e)
        raise HTTPException(502, "Streaming info is unavailable right now.")
