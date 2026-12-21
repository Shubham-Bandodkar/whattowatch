"""Copy the data the running app needs into deploy/data/, small enough for git and Docker.

The full data/movies.db also holds the embeddings cache and the ingestion queue (~157 MB);
the app only needs the titles (~34 MB) plus the vectors (~43 MB).

    python -m scripts.export_deploy_data
    python -m scripts.export_deploy_data --plots-only   # just the Wikipedia plot files
"""
import lzma
import sys
import shutil
import sqlite3

from app import config

SRC = config.DB_PATH.parent
DEST = config.ROOT / "deploy" / "data"
DROP_TABLES = ["embeddings", "ingest_queue", "discover_progress", "discover_progress_tv"]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    if "--plots-only" not in sys.argv:
        export_titles()
    export_plots()
    for f in sorted(DEST.iterdir()):
        print(f"{f.name:<22} {f.stat().st_size / 1e6:6.1f} MB")


def export_titles() -> None:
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


def export_plots() -> None:
    # Wikipedia plots go in without their keyword index (the Docker build rebuilds it) and
    # xz-compressed, to stay under GitHub's 100 MB file limit.
    if config.PLOTS_PATH.exists():
        plain = DEST / "plots.db"
        plain.unlink(missing_ok=True)
        with sqlite3.connect(config.PLOTS_PATH) as src:
            src.execute("VACUUM INTO ?", (str(plain),))
        with sqlite3.connect(plain) as conn:
            conn.execute("DROP TABLE IF EXISTS plot_fts")
            conn.execute("DROP TABLE IF EXISTS checked")
        conn = sqlite3.connect(plain)
        conn.execute("VACUUM")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.close()
        with open(plain, "rb") as src, lzma.open(DEST / "plots.db.xz", "wb", preset=9) as out:
            shutil.copyfileobj(src, out, 1 << 20)
        plain.unlink()
    for path in (config.PASSAGE_VECTORS_PATH, config.PASSAGE_INDEX_PATH):
        if path.exists():
            shutil.copy2(path, DEST / path.name)


if __name__ == "__main__":
    main()
