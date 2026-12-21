"""Embed the Wikipedia plots of well-known titles, a few sentences at a time.

A remembered scene ("only his shoes and hat are left after the train passes") rarely shares
exact words with the plot that describes it, so keyword search alone misses it. Each passage
of 3 sentences gets its own vector, with the same model as the movie vectors; at search
time only the passages of the candidate films are compared (app/plots.py), so this stays fast.

    python -m scripts.embed_passages                # titles with at least 200 votes (~60 MB)
    python -m scripts.embed_passages --min-votes 500

Writes data/passage_vectors.npy (int8, one row per passage) and data/passage_index.npy
(movie id, first row, number of rows).
"""
import argparse
import sqlite3

import numpy as np

from app import config
from app.embeddings import embed_documents
from app.plots import passages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-votes", type=int, default=200)
    args = ap.parse_args()

    db = sqlite3.connect(config.PLOTS_PATH)
    db.execute("ATTACH DATABASE ? AS m", (str(config.DB_PATH),))
    rows = db.execute("SELECT p.id, p.plot FROM plots p JOIN m.movies ON movies.id = p.id "
                      "WHERE movies.vote_count >= ? ORDER BY p.id", (args.min_votes,)).fetchall()
    texts, index = [], []
    for movie_id, plot in rows:
        parts = passages(plot)
        index.append((movie_id, len(texts), len(parts)))
        texts.extend(parts)
    print(f"{len(rows)} titles, {len(texts)} passages")

    vectors = embed_documents(texts)
    # int8 keeps the file a quarter of float32's size; scores change by well under 1%
    np.save(config.PASSAGE_VECTORS_PATH, np.round(vectors * 127).astype(np.int8))
    np.save(config.PASSAGE_INDEX_PATH, np.array(index, dtype=np.int64))
    print("saved", config.PASSAGE_VECTORS_PATH)


if __name__ == "__main__":
    main()
