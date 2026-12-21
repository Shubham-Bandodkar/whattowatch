"""Speed features: request cache, fast model for the rewrite step, low reasoning effort."""
import json

from app import config, llm, query_rewrite, recommender


import pytest


@pytest.fixture(autouse=True)
def temp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache.db")


def test_same_request_is_cached(monkeypatch):
    calls = []
    def fake(query, previous=None, services=None):
        calls.append(query)
        return {"movies": [{"id": 1}], "llm_used": True, "error": None, "debug": {}}
    monkeypatch.setattr(recommender, "_recommend", fake)
    recommender.recommend("Korean  Horror")
    second = recommender.recommend("korean horror")
    assert calls == ["Korean  Horror"] and second["cached"]


def test_fallback_answers_are_not_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(recommender, "_recommend",
                        lambda q, p=None, s=None: calls.append(q) or {"movies": [], "llm_used": False})
    recommender.recommend("x y z")
    recommender.recommend("x y z")
    assert len(calls) == 2


def test_rewrite_uses_fast_model_and_low_effort(monkeypatch):
    sent = {}
    class Resp:
        ok = True
        def json(self):
            return {"choices": [{"message": {"content": json.dumps({"search_text": "s", "titles": []})}}]}
    def fake_post(url, headers, json, timeout):
        sent.update(json, timeout=timeout)
        return Resp()
    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(config, "LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "LLM_FAST_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://example.invalid/v1")
    query_rewrite.rewrite("korean horror")
    assert sent["model"] == "openai/gpt-oss-20b"
    assert sent["reasoning_effort"] == "low" and sent["include_reasoning"] is False
    assert sent["timeout"] == 8


def test_empty_answers_are_not_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(recommender, "_recommend",
                        lambda q, p=None, s=None: calls.append(q) or {"movies": [], "llm_used": True, "error": None})
    recommender.recommend("nothing fits this")
    recommender.recommend("nothing fits this")
    assert len(calls) == 2
