"""Phase 1: pull movies from TMDB into SQLite.

Two resumable steps:
  1. Discover: walk /discover/movie year by year (most-voted first) and queue movie ids.
  2. Details:  fetch /movie/{id} (+ keywords) for queued ids, filter, and store.

Re-running picks up where it stopped. Use --refresh to re-fetch everything.

    python -m scripts.ingest                     # defaults from .env
    python -m scripts.ingest --max-movies 2000   # quick small run
"""
import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from app import config
from app.db import connect
from app.tmdb import TMDB, TMDBError

TMDB_MAX_PAGES = 500  # /discover never returns more than 500 pages per query


def discover(tmdb: TMDB, conn, min_votes: int, start_year: int, end_year: int) -> None:
    """Queue ids of every movie with >= min_votes, one release year at a time."""
    years = range(end_year, start_year - 1, -1)
    for year in tqdm(years, desc="Discover (years)", unit="yr"):
        row = conn.execute("SELECT last_page, total_pages FROM discover_progress WHERE year=?",
                           (year,)).fetchone()
        page = row["last_page"] + 1 if row else 1
        total_pages = row["total_pages"] if row else 1
        while page <= min(total_pages, TMDB_MAX_PAGES):
            data = tmdb.get("/discover/movie", **{
                "primary_release_year": year,
                "vote_count.gte": min_votes,
                "sort_by": "vote_count.desc",
                "include_adult": "false",
                "include_video": "false",
                "language": "en-US",
                "page": page,
            }) or {}
            total_pages = data.get("total_pages", 0)
            if total_pages > TMDB_MAX_PAGES and page == 1:
                tqdm.write(f"  {year}: {total_pages} pages, only the first {TMDB_MAX_PAGES} are reachable")
            conn.executemany(
                "INSERT INTO ingest_queue (id, vote_count) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET vote_count=excluded.vote_count",
                [(m["id"], m.get("vote_count", 0)) for m in data.get("results", [])],
            )
            conn.execute("INSERT OR REPLACE INTO discover_progress VALUES (?, ?, ?)",
                         (year, page, total_pages))
            conn.commit()
            page += 1


def parse_movie(d: dict) -> dict:
    """Turn a TMDB /movie/{id} response into a row for the movies table."""
    release = d.get("release_date") or ""
    return {
        "id": d["id"],
        "title": d.get("title") or d.get("original_title") or "",
        "year": int(release[:4]) if release[:4].isdigit() else None,
        "overview": (d.get("overview") or "").strip(),
        "tagline": (d.get("tagline") or "").strip(),
        "genres": json.dumps([g["name"] for g in d.get("genres", [])]),
        "keywords": json.dumps([k["name"] for k in (d.get("keywords") or {}).get("keywords", [])]),
        "runtime": d.get("runtime") or None,
        "rating": d.get("vote_average"),
        "vote_count": d.get("vote_count") or 0,
        "popularity": d.get("popularity"),
        "poster_path": d.get("poster_path"),
        "original_language": d.get("original_language"),
    }


def skip_reason(d: dict, min_votes: int) -> str | None:
    if d.get("adult"):
        return "adult"
    if not (d.get("overview") or "").strip():
        return "no overview"
    if (d.get("vote_count") or 0) < min_votes:
        return "too few votes"
    return None


def fetch_one(tmdb: TMDB, movie_id: int):
    """Runs in a worker thread. Returns (movie_id, details or None, error or None)."""
    try:
        return movie_id, tmdb.get(f"/movie/{movie_id}", append_to_response="keywords", language="en-US"), None
    except TMDBError as e:
        if "401" in str(e):
            raise
        return movie_id, None, str(e)


def fetch_details(tmdb: TMDB, conn, min_votes: int, max_movies: int, workers: int = 8) -> None:
    """Fetch details for queued ids in parallel (the rate limit still applies), most-voted first."""
    done = conn.execute("SELECT COUNT(*) FROM ingest_queue WHERE status='done'").fetchone()[0]
    remaining = max_movies - done
    if remaining <= 0:
        print(f"Already stored {done} movies (MAX_MOVIES={max_movies}). Nothing to do.")
        return
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM ingest_queue WHERE status IN ('pending', 'error') "
        "ORDER BY vote_count DESC")]
    bar = tqdm(total=min(remaining, len(ids)), desc="Details (movies)", unit="movie")
    stored = 0
    batch_size = 200
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(ids), batch_size):
            if stored >= remaining:
                break
            batch = ids[start:start + batch_size]
            for movie_id, d, error in pool.map(lambda i: fetch_one(tmdb, i), batch):
                if error:
                    conn.execute("UPDATE ingest_queue SET status='error', note=? WHERE id=?",
                                 (error[:200], movie_id))
                    continue
                reason = "not found" if d is None else skip_reason(d, min_votes)
                if reason or stored >= remaining:
                    if reason:
                        conn.execute("UPDATE ingest_queue SET status='skipped', note=? WHERE id=?",
                                     (reason, movie_id))
                        conn.execute("DELETE FROM movies WHERE id=?", (movie_id,))  # a refresh may make it ineligible
                    continue
                row = parse_movie(d)
                cols = ", ".join(row)
                conn.execute(
                    f"INSERT OR REPLACE INTO movies ({cols}, updated_at) "
                    f"VALUES ({', '.join('?' * len(row))}, CURRENT_TIMESTAMP)",
                    list(row.values()),
                )
                conn.execute("UPDATE ingest_queue SET status='done', note=NULL WHERE id=?", (movie_id,))
                stored += 1
                bar.update(1)
            conn.commit()  # save progress after every batch
    bar.close()


def print_summary(conn) -> None:
    q = dict(conn.execute("SELECT status, COUNT(*) FROM ingest_queue GROUP BY status").fetchall())
    n = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    print(f"\nMovies stored: {n}")
    print(f"Queue: {q}")
    for r in conn.execute("SELECT title, year, rating, vote_count FROM movies "
                          "ORDER BY vote_count DESC LIMIT 5"):
        print(f"  {r['title']} ({r['year']})  rating {r['rating']}  votes {r['vote_count']}")


def main() -> None:
    this_year = dt.date.today().year
    p = argparse.ArgumentParser(description="Ingest movies from TMDB into SQLite.")
    p.add_argument("--min-votes", type=int, default=config.MIN_VOTE_COUNT)
    p.add_argument("--max-movies", type=int, default=config.MAX_MOVIES)
    p.add_argument("--start-year", type=int, default=1900)
    p.add_argument("--end-year", type=int, default=this_year)
    p.add_argument("--workers", type=int, default=8, help="parallel requests for the details step")
    p.add_argument("--skip-discover", action="store_true", help="only fetch details for queued ids")
    p.add_argument("--refresh", action="store_true",
                   help="re-run discovery and re-fetch details for every movie (to update data)")
    args = p.parse_args()

    conn = connect(config.DB_PATH)
    if args.refresh:
        conn.execute("DELETE FROM discover_progress")
        conn.execute("UPDATE ingest_queue SET status='pending', note=NULL")
        conn.commit()

    try:
        tmdb = TMDB()
        if not args.skip_discover:
            discover(tmdb, conn, args.min_votes, args.start_year, args.end_year)
        fetch_details(tmdb, conn, args.min_votes, args.max_movies, args.workers)
    except TMDBError as e:
        sys.exit(f"Error: {e}")
    except KeyboardInterrupt:
        conn.commit()
        print("\nStopped. Progress is saved; run the same command to resume.")
    print_summary(conn)


if __name__ == "__main__":
    main()
