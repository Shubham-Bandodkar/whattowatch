""""Like X but Y" searches, against the real database and index (LLM steps replaced)."""
import pytest

from app import recommender
from app.like_but import parse
from app.query_rewrite import Rewrite
from app.retrieval import get_movies


def title_of(movie_id):
    return get_movies([movie_id], "x")[0]["title"]


@pytest.mark.parametrize("query, title, twist", [
    ("like dangal but cricket", "Dangal", "cricket"),
    ("something like Money Heist but Indian", "Money Heist", "Indian"),
    ("movies similar to inception but funnier", "Inception", "funnier"),
    ("like harry potter and the goblet of fire but darker", "Harry Potter and the Goblet of Fire", "darker"),
    ("shows like the office", "The Office", ""),
    ("laal singh chaddha but english", "Laal Singh Chaddha", "english"),   # bare "X but Y"
    ("money heist but indian", "Money Heist", "indian"),
])
def test_parses_like_x_but_y(query, title, twist):
    r = parse(query)
    assert r and title_of(r.movie_id) == title and r.twist == twist


@pytest.mark.parametrize("query", [
    "a love story but sad", "dark but funny", "like a heist but funny", "like harry potter but darker",
    "father trains daughters for wrestling", "romantic comedy",
])
def test_ordinary_searches_are_not_like_searches(query):
    assert parse(query) is None


@pytest.fixture
def no_llm(monkeypatch):
    monkeypatch.setattr(recommender, "rewrite", lambda q: Rewrite(search_text=q, titles=[]))


def test_like_dangal_but_cricket(no_llm):
    c, d = recommender.find_candidates("like dangal but cricket")
    titles = [m["title"] for m in c[:10]]
    assert "Dangal" not in titles and "Chak De! India" in titles
    assert sum(t in titles for t in ["Lagaan: Once Upon a Time in India", "Jersey", "M.S. Dhoni: The Untold Story", "83", "Kai Po Che!"]) >= 2
    assert d["like"]["twist"] == "cricket"


def test_like_money_heist_but_indian_keeps_shows_in_indian_languages(no_llm):
    c, _ = recommender.find_candidates("like money heist but indian")
    assert all(m["media_type"] == "tv" and m["language"] in recommender.INDIAN_LANGUAGES for m in c)
    assert {"Farzi", "Sacred Games"} & {m["title"] for m in c[:10]}


def test_remake_in_another_language_is_found(no_llm):
    # Laal Singh Chaddha is the Hindi remake of Forrest Gump
    c, d = recommender.find_candidates("laal singh chaddha but english")
    assert c[0]["title"] == "Forrest Gump" and all(m["language"] == "en" for m in c)
