"""Title matching against the real database, and the pipeline with a fake LLM."""
import pytest

from app import config

pytestmark = pytest.mark.skipif(not config.DB_PATH.exists(), reason="needs data/movies.db")


def titles(ids):
    import sqlite3
    conn = sqlite3.connect(config.DB_PATH)
    return [conn.execute("SELECT title FROM movies WHERE id=?", (i,)).fetchone()[0] for i in ids]


def test_spelling_variant_finds_title():
    from app.titles import titles_in_query
    assert "Aśoka" in titles(titles_in_query("movie about prince ashoka"))


def test_plain_descriptions_add_no_title_noise():
    from app.titles import titles_in_query
    assert titles_in_query("father trains daughters for a boxing match") == []
    assert titles_in_query("toys come alive when the kids leave the room") == []


def test_llm_title_guesses_only_return_real_movies():
    from app.titles import lookup_titles
    assert titles(lookup_titles(["Asoka (2001)", "A Film That Does Not Exist (2020)"])) == ["Aśoka"]


def test_pipeline_puts_title_match_in_candidates(monkeypatch):
    from app import query_rewrite, recommender
    monkeypatch.setattr(query_rewrite, "call_json", lambda *a, **k: query_rewrite.Rewrite(
        search_text="An ancient Indian prince, Ashoka (Asoka), fights in wars and turns to Buddhism.",
        titles=["Asoka (2001)"]))
    candidates, debug = recommender.find_candidates("movie about prince ashoka")
    assert candidates[0]["title"] == "Aśoka" and len(candidates) == 30


def test_pipeline_survives_llm_failure(monkeypatch):
    from app import query_rewrite, recommender
    def boom(*a, **k):
        raise RuntimeError("no LLM")
    monkeypatch.setattr(query_rewrite, "call_json", boom)
    candidates, debug = recommender.find_candidates("movie about prince ashoka")
    assert debug["search_text"] == "movie about prince ashoka"
    assert "Aśoka" in [m["title"] for m in candidates]  # the title match still works without the LLM


def test_hindi_word_filters_to_hindi_films_without_llm(monkeypatch):
    from app import query_rewrite, recommender
    def boom(*a, **k):
        raise RuntimeError("no LLM")
    monkeypatch.setattr(query_rewrite, "call_json", boom)
    candidates, debug = recommender.find_candidates("hindi movie alien who comes to earth")
    assert debug["filters"] == "Movies, Hindi, Science Fiction"
    assert candidates and all(m["language"] == "hi" for m in candidates)
    assert "Koi... Mil Gaya" in [m["title"] for m in candidates] or "PK" in [m["title"] for m in candidates]


def test_llm_filters_for_years_and_runtime(monkeypatch):
    from app import query_rewrite, recommender
    from app.filters import Filters
    monkeypatch.setattr(query_rewrite, "call_json", lambda *a, **k: query_rewrite.Rewrite(
        search_text="a short romantic comedy", titles=[],
        filters=Filters(languages=["xx", "ko"], year_from=1990, year_to=1999, max_runtime=100)))
    candidates, debug = recommender.find_candidates("short 90s korean romcom")
    assert debug["filters"].startswith("Korean")  # the made-up "xx" was dropped
    assert all(m["language"] == "ko" and 1990 <= m["year"] <= 1999 and m["runtime"] <= 100
               for m in candidates)


def test_genre_word_boosts_tagged_films(monkeypatch):
    from app import query_rewrite, recommender
    def boom(*a, **k):
        raise RuntimeError("no LLM")
    monkeypatch.setattr(query_rewrite, "call_json", boom)
    candidates, debug = recommender.find_candidates("hindi movies about science fiction")
    assert debug["filters"] == "Movies, Hindi, Science Fiction"
    top10 = candidates[:10]
    assert all("Science Fiction" in m["genres"] for m in top10)
    assert "Chak De! India" not in [m["title"] for m in candidates[:15]]


def test_media_type_words():
    from app.filters import media_type_in_text as f
    assert f("korean web series") == "tv"
    assert f("good tv shows like friends") == "tv"
    assert f("show me a movie about dogs") == "movie"
    assert f("show me something funny") is None
    assert f("father trains his daughters to wrestle") is None


def test_series_query_returns_only_tv(monkeypatch):
    from app import query_rewrite, recommender
    def boom(*a, **k):
        raise RuntimeError("no LLM")
    monkeypatch.setattr(query_rewrite, "call_json", boom)
    candidates, debug = recommender.find_candidates("crime series about a chemistry teacher who makes drugs")
    assert debug["filters"].startswith("TV shows")
    assert candidates and all(m["media_type"] == "tv" and m["id"] < 0 for m in candidates)
    assert "Breaking Bad" in [m["title"] for m in candidates[:3]]


def test_keyword_match_finds_film_the_embedding_misses(monkeypatch):
    """'villain came out of an action game' embeds poorly; TMDB's "video game" tag finds Ra.One."""
    from app import recommender
    from app.filters import Filters
    from app.query_rewrite import Rewrite
    fake = Rewrite(search_text="The villain steps out of a video game into the real world.",
                   titles=[], keywords=["video game"], filters=Filters(languages=["hi"], media_type="movie"))
    monkeypatch.setattr(recommender, "rewrite", lambda q: fake)
    candidates, debug = recommender.find_candidates("hindi movie where villan came right out of action game")
    assert "Ra.One" in [m["title"] for m in candidates][:5]
    assert debug["keywords"] == ["video game"]


def test_filter_words_are_dropped_from_search_text():
    from app.filters import without_filter_words
    assert without_filter_words("Hindi movie where villan came out of a game") == "where villan came out of a game"
    assert without_filter_words("hindi") == "hindi"


# Direct title searches: typing a name shows that title first, without an LLM call
from app import recommender  # noqa: E402
def test_typed_title_is_shown_first():
    for q, title in [("kal ho na ho", "Kal Ho Naa Ho"), ("Kal Ho Naa Ho movie", "Kal Ho Naa Ho"),
                     ("lagaan", "Lagaan: Once Upon a Time in India"), ("avengers", "The Avengers"),
                     ("dark knight", "The Dark Knight")]:
        r = recommender.title_result(q)
        assert r and r["movies"][0]["title"] == title and r["movies"][0]["match"] == "title", q
        assert any(m["match"] == "similar" for m in r["movies"])


def test_year_picks_the_right_version():
    assert recommender.title_result("don 1978")["movies"][0]["year"] == 1978


def test_descriptions_are_not_title_searches():
    for q in ["romantic comedy", "boxing", "father trains daughters for a boxing match", "hindi sci-fi"]:
        assert recommender.title_result(q) is None, q


def test_title_search_skips_the_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM called")
    monkeypatch.setattr(recommender, "rewrite", boom)
    monkeypatch.setattr(recommender, "rerank", boom)
    r = recommender.recommend("kal ho na ho")
    assert r["title_search"] and r["movies"][0]["title"] == "Kal Ho Naa Ho"
    # "Not this" backups: more similar titles, none repeating what is shown
    shown = {m["id"] for m in r["movies"]}
    assert len(r["backups"]) == 5 and not shown & {m["id"] for m in r["backups"]}
    assert all(m["match"] == "similar" for m in r["backups"])


# Surprise me: random well-rated titles for a mood, from the real database
def test_surprise_fits_mood_and_filters():
    import json
    from app.surprise import surprise
    for _ in range(5):
        m = surprise("laugh", "movie", "hi")
        assert m and m["media_type"] == "movie" and m["language"] == "hi" and "Comedy" in m["genres"]
        assert "Horror" not in m["genres"]
    m = surprise("scared", "any", "any")
    assert m["rating"] >= 7.0 and m["vote_count"] >= 300 and "Horror" in m["genres"]


def test_surprise_does_not_repeat_excluded_titles():
    from app.surprise import surprise
    seen = []
    for _ in range(8):
        m = surprise("scared", "any", "hi", exclude=seen)
        if m is None:
            break
        assert m["id"] not in seen
        seen.append(m["id"])
    assert len(seen) >= 3


# Search-box suggestions
def test_suggestions_start_with_typed_text_and_forgive_typos():
    from app.titles import suggest
    assert titles(suggest("harry"))[0].startswith("Harry Potter")
    assert titles(suggest("dark kn"))[0] == "The Dark Knight"      # leading "The" is optional
    assert titles(suggest("dangl"))[0] == "Dangal"                  # typo
    assert suggest("x") == [] and len(suggest("the")) <= 6
    assert titles(suggest("kal"))[0] == "Kal Ho Naa Ho"            # whole word, Indian title first
    assert titles(suggest("shaw"))[0] == "The Shawshank Redemption"  # typed letters beat folded spelling ("saw")
