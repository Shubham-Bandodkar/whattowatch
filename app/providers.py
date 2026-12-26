"""Where to watch a title (TMDB watch providers, data by JustWatch), and the "my apps" filter."""
import logging
from concurrent.futures import ThreadPoolExecutor

from app import cache, config
from app.tmdb import TMDB, TMDBError

log = logging.getLogger("plotline")

# The apps a visitor can pick, and how each shows up in TMDB's provider names.
# Names, not ids: TMDB renames and merges services (Hotstar + JioCinema -> JioHotstar).
SERVICES = {
    "netflix": ("Netflix", ["netflix"]),
    "prime": ("Prime Video", ["amazon prime video"]),
    "hotstar": ("JioHotstar", ["hotstar", "jiocinema", "jio cinema"]),
    "zee5": ("Zee5", ["zee5"]),
    "sonyliv": ("SonyLIV", ["sony liv", "sonyliv"]),
    "apple": ("Apple TV", ["apple tv"]),
}
LOOKUP_THREADS = 16  # TMDB lookups at once when filtering candidates
LOOKUP_BATCH = 32    # check candidates in batches, best first, and stop once enough are found
# One pool for the server's whole life: its threads keep their TMDB connections open between
# searches, instead of a new pool (and a new secure connection per thread) for every search
_lookup_pool = ThreadPoolExecutor(LOOKUP_THREADS, thread_name_prefix="tmdb")
LIVE_REQUESTS_PER_SECOND = 40   # TMDB allows about 50 a second; a visitor is waiting

_tmdb: TMDB | None = None


def _tmdb_client() -> TMDB:
    global _tmdb
    if _tmdb is None:
        _tmdb = TMDB(requests_per_second=LIVE_REQUESTS_PER_SECOND)  # raises TMDBError when TMDB_API_KEY is missing
    return _tmdb


def _provider_list(region: dict, *keys: str) -> list[dict]:
    seen, out = set(), []
    for key in keys:
        for p in sorted(region.get(key) or [], key=lambda p: p.get("display_priority", 999)):
            if p["provider_name"] not in seen:
                seen.add(p["provider_name"])
                out.append({"name": p["provider_name"], "logo": p.get("logo_path")})
    return out


def providers(tmdb_id: int, media_type: str, country: str = config.DEFAULT_COUNTRY) -> dict:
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


def parse_services(text: str | None) -> list[str]:
    """"netflix,prime" -> ["netflix", "prime"]; unknown names are ignored."""
    return [s for s in dict.fromkeys((text or "").lower().replace(" ", "").split(",")) if s in SERVICES]


def streams_on(movie: dict, services: list[str]) -> list[str]:
    """Which of the chosen apps stream this title (included in the plan, not rent or buy)."""
    try:
        names = [p["name"].lower() for p in providers(movie["tmdb_id"], movie["media_type"])["stream"]]
    except TMDBError as e:
        log.warning("Provider lookup failed for %s: %s", movie.get("title"), e)
        return []
    return [s for s in services if any(alias in n for n in names for alias in SERVICES[s][1])]


def keep_on_services(movies: list[dict], services: list[str], limit: int) -> list[dict]:
    """The first `limit` movies that stream on one of the chosen apps, in the same order.
    Each kept movie gets "on_services": the chosen apps it is on."""
    if not services:
        return movies[:limit]
    kept = []
    for start in range(0, len(movies), LOOKUP_BATCH):
        batch = movies[start:start + LOOKUP_BATCH]
        found = _lookup_pool.map(lambda m: streams_on(m, services), batch)
        kept += [{**m, "on_services": on} for m, on in zip(batch, found) if on]
        if len(kept) >= limit:
            break
    return kept[:limit]


TRAILER_CACHE_DAYS = 7
TYPE_ORDER = {"Trailer": 0, "Teaser": 1}
LANG_ORDER = {"en": 0, "hi": 1}


def trailer(tmdb_id: int, media_type: str) -> dict:
    """The best YouTube trailer for a title: {"key": <YouTube id>, "name": ...}, or {"key": None}.
    Prefers official trailers, then teasers; English or Hindi first. Saved for a week."""
    cache_key = f"trailer:{media_type}:{tmdb_id}"
    saved = cache.get(cache_key)
    if saved is not None:
        return saved
    data = _tmdb_client().get(f"/{media_type}/{tmdb_id}/videos", max_retries=2) or {}
    videos = [v for v in data.get("results") or []
              if v.get("site") == "YouTube" and v.get("type") in TYPE_ORDER and v.get("key")]
    videos.sort(key=lambda v: (TYPE_ORDER[v["type"]], not v.get("official"),
                               LANG_ORDER.get(v.get("iso_639_1"), 2), v.get("published_at") or ""))
    result = {"key": videos[0]["key"], "name": videos[0].get("name")} if videos else {"key": None}
    cache.put(cache_key, result, TRAILER_CACHE_DAYS * 86400)
    return result
