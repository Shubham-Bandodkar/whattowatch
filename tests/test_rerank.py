"""Rerank validation and fallbacks, with the LLM call replaced by fakes."""
import pytest

from app import rerank as R

CANDIDATES = [
    {"id": i, "title": f"Movie {i}", "year": 2000 + i, "genres": ["Horror"], "runtime": 90,
     "rating": 7.0, "overview": "A plot."} for i in range(1, 31)
]


def fake_llm(picks):
    def call(_msg):
        if isinstance(picks, Exception):
            raise picks
        return R.Picks.model_validate(picks)
    return call


def test_valid_picks_are_returned_in_llm_order(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [
        {"id": 7, "reason": "r7"}, {"id": 3, "reason": "r3"}, {"id": 12, "reason": "r12"},
        {"id": 1, "reason": "r1"}, {"id": 30, "reason": "r30"}]}))
    out = R.rerank("q", CANDIDATES)
    assert out["llm_used"] and [m["id"] for m in out["movies"]] == [7, 3, 12, 1, 30]
    assert out["movies"][0]["reason"] == "r7"


def test_invented_and_duplicate_picks_are_dropped(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [
        {"id": 999, "reason": "not a candidate"}, {"id": 2, "reason": "ok"},
        {"id": 2, "reason": "dup"}, {"id": 5, "reason": "ok"}]}))
    out = R.rerank("q", CANDIDATES)
    assert [m["id"] for m in out["movies"]] == [2, 5]


def test_more_than_five_is_capped_and_rest_become_backups(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [{"id": i, "reason": "x"} for i in range(1, 10)]}))
    out = R.rerank("q", CANDIDATES)
    assert [m["id"] for m in out["movies"]] == [1, 2, 3, 4, 5]
    assert [m["id"] for m in out["backups"]] == [6, 7, 8, 9]


def test_backups_include_loose_picks_left_out(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [
        {"id": 1, "reason": "x"}, {"id": 2, "reason": "x"}, {"id": 3, "reason": "x"},
        {"id": 4, "reason": "x", "match": "loose"}, {"id": 999, "reason": "invented"}]}))
    out = R.rerank("q", CANDIDATES)
    assert [m["id"] for m in out["movies"]] == [1, 2, 3]
    assert [(m["id"], m["match"]) for m in out["backups"]] == [(4, "loose")]


@pytest.mark.parametrize("failure", [
    ValueError("bad json"), RuntimeError("network down"), {"picks": [{"id": 999, "reason": "x"}]},
])
def test_failures_fall_back_to_retrieval_order(monkeypatch, failure):
    monkeypatch.setattr(R, "call_llm", fake_llm(failure))
    out = R.rerank("q", CANDIDATES)
    assert not out["llm_used"] and out["error"]
    assert [m["id"] for m in out["movies"]] == [1, 2, 3, 4, 5]
    assert all(m["reason"] is None for m in out["movies"])
    assert [m["id"] for m in out["backups"]] == [6, 7, 8, 9, 10]


def test_malformed_json_from_provider_is_caught(monkeypatch):
    def bad(_msg):
        return R.Picks.model_validate_json("{not json")
    monkeypatch.setattr(R, "call_llm", bad)
    assert not R.rerank("q", CANDIDATES)["llm_used"]


def test_follow_up_includes_previous_query():
    msg = R.build_user_message("less gore", CANDIDATES[:1], previous_query="cabin slasher")
    assert "cabin slasher" in msg and "less gore" in msg and "id=1" in msg


def test_loose_picks_only_fill_in_when_few_strong(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [
        {"id": 1, "reason": "a", "match": "loose"}, {"id": 2, "reason": "b"},
        {"id": 3, "reason": "c", "match": "loose"}, {"id": 4, "reason": "d", "match": "loose"},
        {"id": 5, "reason": "e", "match": "loose"}, {"id": 6, "reason": "f", "match": "loose"}]}))
    out = R.rerank("q", CANDIDATES)["movies"]
    assert [m["id"] for m in out] == [2, 1, 3, 4]          # strong first, at most 3 loose
    assert [m["match"] for m in out] == ["strong", "loose", "loose", "loose"]


def test_loose_picks_dropped_when_enough_strong(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": [
        {"id": 1, "reason": "a"}, {"id": 2, "reason": "b"}, {"id": 3, "reason": "c"},
        {"id": 4, "reason": "d", "match": "loose"}]}))
    assert [m["id"] for m in R.rerank("q", CANDIDATES)["movies"]] == [1, 2, 3]


def test_empty_picks_means_nothing_fits(monkeypatch):
    monkeypatch.setattr(R, "call_llm", fake_llm({"picks": []}))
    out = R.rerank("q", CANDIDATES)
    assert out["llm_used"] and out["movies"] == []
