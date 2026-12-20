"""Copy the data the running app needs into deploy/data/, small enough for git and Docker.

The full data/movies.db also holds the embeddings cache and the ingestion queue (~157 MB);
the app only needs the titles (~34 MB) plus the vectors (~43 MB).

    python -m scripts.export_deploy_data
"""
import shutil
import sqlite3

from app import config

SRC = config.DB_PATH.parent
DEST = config.ROOT / "deploy" / "data"
DROP_TABLES = ["embeddings", "ingest_queue", "discover_progress", "discover_progress_tv"]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    db = DEST / "movies.db"
    db.unlink(missing_ok=True)
    with sqlite3.connect(config.DB_PATH) as src:
        src.execute("VACUUM INTO ?", (str(db),))       # a consistent copy, even while the app runs
    conn = sqlite3.connect(db)
    for table in DROP_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.commit()
    conn.execute("VACUUM")
    conn.execute("PRAGMA journal_mode=DELETE")         # single file, no -wal sidecar
    conn.close()
    for name in ("vectors.npy", "movie_ids.npy", "index_meta.json"):
        shutil.copy2(SRC / name, DEST / name)
    for f in sorted(DEST.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
