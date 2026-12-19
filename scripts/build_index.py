"""Phase 2: embed every movie and build a FAISS index on disk.

Re-runnable: embeddings are cached in SQLite by a hash of each movie's text, so after
a data refresh only new or changed movies get embedded again. The index itself is
always rebuilt from the cache (fast) and swapped in atomically.

    python -m scripts.build_index
"""
import argparse
import datetime as dt
import hashlib
import json
import os

import faiss
import numpy as np

from app import config
from app.db import connect
from app.embeddings import MODEL_NAME, embed_documents, movie_text

INDEX_PATH = config.DB_PATH.parent / "movies.faiss"
IDS_PATH = config.DB_PATH.parent / "movie_ids.npy"      # vector position -> TMDB movie id
META_PATH = config.DB_PATH.parent / "index_meta.json"

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    id        INTEGER PRIMARY KEY,   -- TMDB movie id
    model     TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    vector    BLOB NOT NULL          -- float32 bytes
);
"""


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description="Embed movies and build the FAISS index.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--rebuild", action="store_true", help="ignore cached embeddings")
    args = p.parse_args()

    conn = connect(config.DB_PATH)
    conn.executescript(CACHE_SCHEMA)

    movies = conn.execute("SELECT * FROM movies ORDER BY id").fetchall()
    texts = {m["id"]: movie_text(m) for m in movies}
    cached = {r["id"]: r for r in conn.execute(
        "SELECT id, text_hash FROM embeddings WHERE model=?", (MODEL_NAME,))}

    todo = [i for i, t in texts.items()
            if args.rebuild or i not in cached or cached[i]["text_hash"] != text_hash(t)]
    print(f"{len(movies)} movies, {len(movies) - len(todo)} cached, {len(todo)} to embed with {MODEL_NAME}")

    # Embed in chunks and save each chunk, so an interrupted run keeps its work
    chunk = 2048
    for start in range(0, len(todo), chunk):
        ids = todo[start:start + chunk]
        print(f"  embedding {start + 1}-{start + len(ids)} of {len(todo)}")
        vecs = embed_documents([texts[i] for i in ids], batch_size=args.batch_size)
        conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                         [(i, MODEL_NAME, text_hash(texts[i]), v.tobytes()) for i, v in zip(ids, vecs)])
        conn.commit()

    # Drop cache rows for movies that no longer exist
    conn.execute("DELETE FROM embeddings WHERE id NOT IN (SELECT id FROM movies) OR model != ?", (MODEL_NAME,))
    conn.commit()

    # Build the index from the cache. Vectors are normalized, so inner product = cosine similarity.
    rows = conn.execute("SELECT id, vector FROM embeddings ORDER BY id").fetchall()
    ids = np.array([r["id"] for r in rows], dtype="int64")
    matrix = np.vstack([np.frombuffer(r["vector"], dtype="float32") for r in rows])
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    # Write to temp files, then rename, so a running app never sees a half-written index
    faiss.write_index(index, str(INDEX_PATH) + ".tmp")
    with open(str(IDS_PATH) + ".tmp", "wb") as f:
        np.save(f, ids)
    meta = {"model": MODEL_NAME, "count": int(index.ntotal), "dim": int(matrix.shape[1]),
            "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    with open(str(META_PATH) + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    for path in (INDEX_PATH, IDS_PATH, META_PATH):
        os.replace(str(path) + ".tmp", path)
    print(f"Saved {INDEX_PATH.name} ({index.ntotal} vectors, dim {meta['dim']}) and {IDS_PATH.name}")


if __name__ == "__main__":
    main()
