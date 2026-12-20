"""A small key-value cache on disk (SQLite), so saved answers survive a server restart.

Used for AI answers (repeat searches cost no LLM calls) and streaming platforms (one TMDB call
per title per day). Also keeps the daily LLM call counter. It's a separate file from movies.db,
so refreshing the movie data never touches it. Safe to delete at any time.
"""
import json
import sqlite3
import threading
import time

from app import config

_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(config.CACHE_PATH, timeout=5)
    conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, expires REAL)")
    conn.execute("CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, n INTEGER)")
    return conn


def get(key: str):
    """The saved value, or None if missing or expired. Never raises: a broken cache is a miss."""
    try:
        with _lock, _conn() as conn:
            row = conn.execute("SELECT value, expires FROM cache WHERE key = ?", (key,)).fetchone()
        if row and row[1] > time.time():
            return json.loads(row[0])
    except Exception:
        pass
    return None


def put(key: str, value, ttl_seconds: float) -> None:
    try:
        with _lock, _conn() as conn:
            conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
                         (key, json.dumps(value), time.time() + ttl_seconds))
            if int(time.time()) % 50 == 0:   # now and then, drop expired entries
                conn.execute("DELETE FROM cache WHERE expires < ?", (time.time(),))
    except Exception:
        pass


def size() -> int:
    try:
        with _lock, _conn() as conn:
            return conn.execute("SELECT count(*) FROM cache WHERE expires > ?", (time.time(),)).fetchone()[0]
    except Exception:
        return 0


def incr(name: str, by: int = 1) -> int:
    """Add to a named counter and return the new total."""
    with _lock, _conn() as conn:
        conn.execute("INSERT INTO counters VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET n = n + ?",
                     (name, by, by))
        return conn.execute("SELECT n FROM counters WHERE name = ?", (name,)).fetchone()[0]


def counter(name: str) -> int:
    try:
        with _lock, _conn() as conn:
            row = conn.execute("SELECT n FROM counters WHERE name = ?", (name,)).fetchone()
        return row[0] if row else 0
    except Exception:
        return 0
