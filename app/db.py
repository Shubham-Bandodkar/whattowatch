"""SQLite storage for movie metadata and ingestion progress."""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    id                INTEGER PRIMARY KEY,   -- TMDB movie id
    title             TEXT NOT NULL,
    year              INTEGER,
    overview          TEXT NOT NULL,
    tagline           TEXT,
    genres            TEXT,                  -- JSON list of names
    keywords          TEXT,                  -- JSON list of names
    runtime           INTEGER,               -- minutes
    rating            REAL,                  -- TMDB vote_average (0-10)
    vote_count        INTEGER,
    popularity        REAL,
    poster_path       TEXT,
    original_language TEXT,
    updated_at        TEXT DEFAULT CURRENT_TIMESTAMP
);

-- Every id found via /discover. status: pending | done | skipped | error
CREATE TABLE IF NOT EXISTS ingest_queue (
    id         INTEGER PRIMARY KEY,
    vote_count INTEGER,                      -- from /discover, to fetch popular movies first
    status     TEXT NOT NULL DEFAULT 'pending',
    note       TEXT
);

-- Last /discover page fetched per release year, so discovery can resume.
CREATE TABLE IF NOT EXISTS discover_progress (
    year        INTEGER PRIMARY KEY,
    last_page   INTEGER NOT NULL,
    total_pages INTEGER NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn
