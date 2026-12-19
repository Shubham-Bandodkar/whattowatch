"""A tiny fake TMDB server for testing ingestion offline (no API key needed)."""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# 3 movies per year for 2020-2022, plus a few that must be filtered out
MOVIES = {}
for year in (2020, 2021, 2022):
    for n in range(3):
        mid = year * 10 + n
        MOVIES[mid] = {
            "id": mid, "title": f"Movie {mid}", "release_date": f"{year}-05-01",
            "overview": f"Plot of movie {mid}.", "tagline": "A tagline",
            "genres": [{"id": 27, "name": "Horror"}], "runtime": 95,
            "vote_average": 6.5, "vote_count": 500 - n, "popularity": 12.3,
            "poster_path": f"/p{mid}.jpg", "original_language": "en", "adult": False,
            "keywords": {"keywords": [{"id": 1, "name": "slasher"}]},
        }
MOVIES[20200]["overview"] = ""          # no overview -> skipped
MOVIES[20211]["vote_count"] = 3          # too few votes on details -> skipped
MISSING_ID = 20229                       # appears in discover, 404 on details
PAGE_SIZE = 2


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *a):
        pass

    def send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if code == 429:
            self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        Handler.calls += 1
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if q.get("api_key") != "test-key":
            return self.send(401, {"status_message": "Invalid API key"})
        if random.random() < 0.15:  # simulate rate limiting
            return self.send(429, {"status_message": "Too many requests"})
        if url.path == "/3/discover/movie":
            year = int(q["primary_release_year"])
            items = [m for m in MOVIES.values() if m["release_date"].startswith(str(year))]
            if year == 2022:
                items.append({"id": MISSING_ID, "vote_count": 1000})
            page = int(q.get("page", 1))
            total_pages = max(1, -(-len(items) // PAGE_SIZE))
            chunk = items[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
            return self.send(200, {"page": page, "total_pages": total_pages,
                                   "results": [{"id": m["id"], "vote_count": m["vote_count"]} for m in chunk]})
        if url.path.startswith("/3/movie/"):
            mid = int(url.path.rsplit("/", 1)[1])
            if mid in MOVIES:
                return self.send(200, MOVIES[mid])
            return self.send(404, {"status_message": "Not found"})
        self.send(404, {})


def start() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/3"
