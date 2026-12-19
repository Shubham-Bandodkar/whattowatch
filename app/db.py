"""SQLite storage for movie and TV show metadata and ingestion progress.

Movies and TV shows share the `movies` table. TMDB movie ids and TV ids overlap, so a TV show
is stored under its negative TMDB id (Breaking Bad, TMDB tv/1396, is id -1396 here).
"""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    id                INTEGER PRIMARY KEY,   -- TMDB movie id, or -(TMDB tv id) for TV shows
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
    updated_at        TEXT DEFAULT CURRENT_TIMESTAMP,
    media_type        TEXT NOT NULL DEFAULT 'movie',  -- 'movie' | 'tv'
    seasons           INTEGER,               -- TV only
    episodes          INTEGER                -- TV only
);

-- Every id found via /discover. status: pending | done | skipped | error
CREATE TABLE IF NOT EXISTS ingest_queue (
    id         INTEGER PRIMARY KEY,           -- same id scheme as movies (negative = TV)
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
CREATE TABLE IF NOT EXISTS discover_progress_tv (
    year        INTEGER PRIMARY KEY,
    last_page   INTEGER NOT NULL,
    total_pages INTEGER NOT NULL
);
"""

# Columns added after the first release: added to older databases on connect
NEW_COLUMNS = {"media_type": "TEXT NOT NULL DEFAULT 'movie'", "seasons": "INTEGER", "episodes": "INTEGER"}


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    have = {r[1] for r in conn.execute("PRAGMA table_info(movies)")}
    for col, decl in NEW_COLUMNS.items():
        if col not in have:
            conn.execute(f"ALTER TABLE movies ADD COLUMN {col} {decl}")
    conn.commit()
    return conn
