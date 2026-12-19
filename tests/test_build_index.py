"""Tests for scripts/build_index.py with a fake embedding function (no model download)."""
import hashlib
import json
import sys

import faiss
import numpy as np

from app.db import connect
from scripts import build_index


def fake_embed(texts, batch_size=64, show_progress=True):
    vecs = np.array([np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype="uint8")[:8] for t in texts],
                    dtype="float32") + 1
    calls.append(len(texts))
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


calls = []


def add_movie(conn, mid, title, overview):
    conn.execute("INSERT OR REPLACE INTO movies (id, title, year, overview, tagline, genres, keywords) "
                 "VALUES (?, ?, 2020, ?, '', ?, ?)", (mid, title, overview, json.dumps(["Horror"]), "[]"))
    conn.commit()


def test_index_is_incremental(tmp_path, monkeypatch):
    db = tmp_path / "movies.db"
    monkeypatch.setattr(build_index.config, "DB_PATH", db)
    for name in ("INDEX_PATH", "IDS_PATH", "META_PATH"):
        monkeypatch.setattr(build_index, name, tmp_path / getattr(build_index, name).name)
    monkeypatch.setattr(build_index, "embed_documents", fake_embed)
    monkeypatch.setattr(sys, "argv", ["build_index"])

    conn = connect(db)
    for i in range(1, 4):
        add_movie(conn, i, f"Movie {i}", f"Plot {i}")

    calls.clear()
    build_index.main()
    assert calls == [3]
    index = faiss.read_index(str(build_index.INDEX_PATH))
    ids = np.load(build_index.IDS_PATH)
    assert index.ntotal == 3 and list(ids) == [1, 2, 3]

    # Re-run with no changes: nothing re-embedded
    calls.clear()
    build_index.main()
    assert calls == []

    # Change one movie, add one, delete one: only 2 embedded, index has 3
    add_movie(conn, 2, "Movie 2", "A new plot")
    add_movie(conn, 4, "Movie 4", "Plot 4")
    conn.execute("DELETE FROM movies WHERE id=1")
    conn.commit()
    calls.clear()
    build_index.main()
    assert calls == [2]
    assert list(np.load(build_index.IDS_PATH)) == [2, 3, 4]
