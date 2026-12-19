"""End-to-end test of scripts/ingest.py against the fake TMDB server."""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from tests import fake_tmdb

ROOT = Path(__file__).resolve().parent.parent


def run_ingest(db: Path, base_url: str, *args: str) -> str:
    env = {**os.environ, "TMDB_API_KEY": "test-key", "TMDB_BASE_URL": base_url,
           "DB_PATH": str(db), "TMDB_REQUESTS_PER_SECOND": "200", "MIN_VOTE_COUNT": "50"}
    out = subprocess.run([sys.executable, "-m", "scripts.ingest", "--start-year", "2020",
                          "--end-year", "2022", *args],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    return out.stdout + out.stderr


def test_ingest_filters_and_resumes(tmp_path):
    server, url = fake_tmdb.start()
    db = tmp_path / "movies.db"
    try:
        # First run stops early (max 3 movies) -- like an interrupted run
        run_ingest(db, url, "--max-movies", "3")
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 3

        # Second run resumes and finishes without refetching what it has
        run_ingest(db, url, "--max-movies", "100")
        titles = {r[0] for r in conn.execute("SELECT title FROM movies")}
        # 9 fake movies, minus one with no overview and one with too few votes
        assert len(titles) == 7
        assert "Movie 20200" not in titles and "Movie 20211" not in titles

        status = dict(conn.execute("SELECT id, status FROM ingest_queue"))
        assert status[fake_tmdb.MISSING_ID] == "skipped"

        row = conn.execute("SELECT year, genres, keywords, runtime FROM movies WHERE id=20221").fetchone()
        assert row == (2022, '["Horror"]', '["slasher"]', 95)
    finally:
        server.shutdown()


def test_bad_key_gives_clear_error(tmp_path):
    server, url = fake_tmdb.start()
    env = {**os.environ, "TMDB_API_KEY": "wrong", "TMDB_BASE_URL": url, "DB_PATH": str(tmp_path / "m.db")}
    out = subprocess.run([sys.executable, "-m", "scripts.ingest", "--start-year", "2022"],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    server.shutdown()
    assert out.returncode != 0 and "401" in out.stderr
