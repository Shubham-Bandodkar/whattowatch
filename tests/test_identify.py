"""'What's that movie' searches: when nothing fits, the bigger model is asked once to recall it."""
from unittest import mock

from app import recommender, query_rewrite

QUERY = "man gets killed on railway track and only his shoes and hat is left after the passing of train"


def test_identify_adds_the_remembered_film():
    rw = query_rewrite.Rewrite(search_text="A man is killed by a train; only his hat and shoes remain.", titles=[])
    calls = []

    def fake_rerank(query, candidates, previous_query=None):
        calls.append(candidates)
        noted = [m for m in candidates if m.get("note") == recommender.GUESS_NOTE]
        movies = [{**m, "match": "strong", "reason": "x"} for m in noted]
        return {"movies": movies, "backups": [], "llm_used": True, "error": None}

    with mock.patch.object(recommender, "rewrite", return_value=rw), \
         mock.patch.object(recommender, "rerank", side_effect=fake_rerank), \
         mock.patch.object(recommender, "identify", return_value=["Fried Green Tomatoes (1991)"]):
        result = recommender._recommend(QUERY)
    assert len(calls) == 2
    assert result["movies"][0]["title"] == "Fried Green Tomatoes"
    assert result["debug"]["identified"] == ["Fried Green Tomatoes"]


def test_no_second_call_when_picks_fit():
    rw = query_rewrite.Rewrite(search_text="a boxing film", titles=[])
    ok = {"movies": [{"id": 1, "title": "x", "match": "strong"}], "backups": [], "llm_used": True, "error": None}
    with mock.patch.object(recommender, "rewrite", return_value=rw), \
         mock.patch.object(recommender, "rerank", return_value=ok), \
         mock.patch.object(recommender, "identify") as ident:
        recommender._recommend("a boxing film")
    ident.assert_not_called()
