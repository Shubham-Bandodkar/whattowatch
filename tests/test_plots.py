"""Plot search over full Wikipedia plots (app/plots.py), on a tiny made-up database."""
import sqlite3

import numpy as np
import pytest

from app import config, plots
from scripts.import_plots import clean_wikitext, tidy

PLOTS = {
    1: "Andy is sent to prison. He meets Red. He digs a tunnel for years. He escapes through the sewage pipe and stands in the rain.",
    2: "Two friends open a cafe in a small town. Buddy is killed by a train. Years later the cafe closes.",
    3: "A girl travels by train to meet her family. She talks nonstop. She misses the train at a small station.",
}


@pytest.fixture
def plot_db(tmp_path, monkeypatch):
    movies = tmp_path / "movies.db"
    with sqlite3.connect(movies) as m:
        m.execute("CREATE TABLE movies (id INTEGER PRIMARY KEY, original_language TEXT, year INT, "
                  "runtime INT, media_type TEXT, genres TEXT)")
        m.executemany("INSERT INTO movies VALUES (?, 'en', 2000, 120, 'movie', '[]')", [(i,) for i in PLOTS])
    db_path = tmp_path / "plots.db"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE plots (id INTEGER PRIMARY KEY, article TEXT, plot TEXT)")
        db.executemany("INSERT INTO plots VALUES (?, '', ?)", PLOTS.items())
        plots.build_fts(db)
    monkeypatch.setattr(config, "DB_PATH", movies)
    monkeypatch.setattr(config, "PLOTS_PATH", db_path)
    plots._conn.cache_clear()
    plots._passage_index.cache_clear()
    yield tmp_path
    plots._conn.cache_clear()
    plots._passage_index.cache_clear()


def test_rare_words_find_the_film(plot_db):
    hits = plots.plot_hits("a man escapes prison through a sewage pipe", None)
    assert list(hits)[0] == 1 and hits[1] == 1.0


def test_passages_are_a_few_sentences_each():
    parts = plots.passages(PLOTS[1])
    assert len(parts) == 2 and parts[1] == "He escapes through the sewage pipe and stands in the rain."


def test_passage_matches_compares_only_the_given_films(plot_db, monkeypatch):
    # 4 passages in all: film 1 has two, films 2 and 3 one each. Vectors point along one axis each.
    vectors = np.zeros((4, 3), dtype=np.int8)
    vectors[0, 0] = vectors[1, 1] = vectors[2, 2] = vectors[3, 0] = 127
    np.save(plot_db / "pv.npy", vectors)
    np.save(plot_db / "pi.npy", np.array([(1, 0, 2), (2, 2, 1), (3, 3, 1)], dtype=np.int64))
    monkeypatch.setattr(config, "PASSAGE_VECTORS_PATH", plot_db / "pv.npy")
    monkeypatch.setattr(config, "PASSAGE_INDEX_PATH", plot_db / "pi.npy")
    found = plots.passage_matches([np.array([0, 1, 0], dtype="float32")], [1, 3])
    assert set(found) == {1, 3}
    assert found[1][0] == pytest.approx(1.0) and found[1][1].startswith("He escapes")
    assert found[3][0] == pytest.approx(0.0)


def test_wikitext_is_cleaned_including_links_inside_captions():
    raw = ("[[File:M.jpg|thumb|A scene from [[Metropolis (film)|Metropolis]]]] Fredersen "
           "[[take]]s the [[map|maps]]<ref>x</ref> to DEA&nbsp;agents.{{cn}}")
    assert clean_wikitext(raw) == "Fredersen takes the maps to DEA agents."
    assert tidy("from Metropolis]] Fredersen |alt=A white house. Next") == "from Metropolis Fredersen . Next"
