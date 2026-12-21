"""Phase 6: rate limits, the daily LLM budget, the disk cache and the API's input checks."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import cache, config, guard, llm, main, recommender


@pytest.fixture(autouse=True)
def temp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache.db")


def test_rate_limit_per_minute():
    limiter = guard.RateLimiter(per_minute=3, per_day=0)
    for _ in range(3):
        limiter.check("1.2.3.4")
    with pytest.raises(HTTPException) as e:
        limiter.check("1.2.3.4")
    assert e.value.status_code == 429 and "Retry-After" in e.value.headers
    limiter.check("5.6.7.8")            # other visitors are not affected


def test_rate_limit_per_day():
    limiter = guard.RateLimiter(per_minute=0, per_day=2)
    limiter.check("a"); limiter.check("a")
    with pytest.raises(HTTPException) as e:
        limiter.check("a")
    assert "today" in e.value.detail


def test_daily_llm_budget_stops_calls(monkeypatch):
    monkeypatch.setattr(config, "LLM_DAILY_CAP", 2)
    guard.spend_llm_call(); guard.spend_llm_call()
    with pytest.raises(guard.LLMBudgetExceeded):
        llm.call_json("s", "u", recommender.Filters)
    assert guard.llm_calls_today() == 2


def test_cache_round_trip_and_expiry():
    cache.put("k", {"a": 1}, ttl_seconds=60)
    cache.put("old", {"a": 2}, ttl_seconds=-1)
    assert cache.get("k") == {"a": 1} and cache.get("old") is None and cache.get("missing") is None


def test_answers_survive_a_restart(monkeypatch):
    """The answer cache lives on disk, so a new process (simulated: nothing in memory) still hits."""
    calls = []
    monkeypatch.setattr(recommender, "_recommend",
                        lambda q, p=None, s=None: calls.append(q) or {"movies": [{"id": 1}], "llm_used": True, "error": None})
    recommender.recommend("korean horror")
    assert recommender.recommend("Korean   HORROR")["cached"] and calls == ["korean horror"]


def test_api_rejects_bad_queries_and_limits_visitors(monkeypatch):
    monkeypatch.setattr(main, "recommend", lambda q, p=None, s=None: {"movies": [], "llm_used": True, "error": None})
    monkeypatch.setattr(main, "ai_limiter", guard.RateLimiter(per_minute=2, per_day=0))
    client = TestClient(main.app)       # no `with`: skips the startup warm-up
    assert client.get("/api/recommend", params={"q": "  a "}).status_code == 422
    assert client.get("/api/recommend", params={"q": "x" * 301}).status_code == 422
    assert client.get("/api/recommend", params={"q": "korean horror"}).status_code == 200
    r = client.get("/api/recommend", params={"q": "korean horror"}, headers={"x-forwarded-for": "9.9.9.9"})
    assert r.status_code == 200          # a different visitor
    assert client.get("/api/recommend", params={"q": "korean horror"}).status_code == 200
    r = client.get("/api/recommend", params={"q": "korean horror"})
    assert r.status_code == 429 and "Try again" in r.json()["detail"]


def test_providers_are_cached(monkeypatch):
    calls = []
    class FakeTMDB:
        def get(self, path, max_retries=5):
            calls.append(path)
            return {"results": {"IN": {"flatrate": [{"provider_name": "Netflix", "logo_path": "/n.png"}]}}}
    from app import providers
    monkeypatch.setattr(providers, "_tmdb", FakeTMDB())
    first = providers.providers(550, "movie", "IN")
    second = providers.providers(550, "movie", "IN")
    assert first == second and first["stream"][0]["name"] == "Netflix" and len(calls) == 1


def test_apps_filter_keeps_only_titles_on_those_apps(monkeypatch):
    from app import providers
    on = {1: ["Netflix"], 2: ["Amazon Prime Video"], 3: ["JioHotstar", "Netflix"], 4: []}
    monkeypatch.setattr(providers, "providers", lambda tid, mt, country="IN": {
        "stream": [{"name": n} for n in on[tid]], "rent": [], "buy": []})
    movies = [{"tmdb_id": i, "media_type": "movie", "title": str(i)} for i in (1, 2, 3, 4)]
    assert providers.parse_services("Netflix, prime,bogus,netflix") == ["netflix", "prime"]
    kept = providers.keep_on_services(movies, ["netflix"], 10)
    assert [m["tmdb_id"] for m in kept] == [1, 3] and kept[1]["on_services"] == ["netflix"]
    assert [m["tmdb_id"] for m in providers.keep_on_services(movies, ["prime", "hotstar"], 10)] == [2, 3]
    assert providers.keep_on_services(movies, [], 2) == movies[:2]   # no apps chosen: no filter


def test_trailer_prefers_official_trailer_and_is_cached(monkeypatch):
    from app import providers
    calls = []
    class FakeTMDB:
        def get(self, path, max_retries=5):
            calls.append(path)
            return {"results": [
                {"site": "YouTube", "type": "Clip", "official": True, "iso_639_1": "en", "key": "clip"},
                {"site": "YouTube", "type": "Teaser", "official": True, "iso_639_1": "en", "key": "teaser"},
                {"site": "YouTube", "type": "Trailer", "official": False, "iso_639_1": "en", "key": "fan"},
                {"site": "YouTube", "type": "Trailer", "official": True, "iso_639_1": "hi", "key": "best"},
                {"site": "Vimeo", "type": "Trailer", "official": True, "iso_639_1": "en", "key": "vimeo"}]}
    monkeypatch.setattr(providers, "_tmdb", FakeTMDB())
    assert providers.trailer(1, "movie")["key"] == "best"
    assert providers.trailer(1, "movie")["key"] == "best" and len(calls) == 1
