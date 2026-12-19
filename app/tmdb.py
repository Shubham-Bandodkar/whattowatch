"""Minimal TMDB API client with rate limiting and retries."""
import threading
import time

import requests

from app import config


class TMDBError(Exception):
    pass


class TMDB:
    def __init__(self, api_key: str = config.TMDB_API_KEY,
                 base_url: str = config.TMDB_BASE_URL,
                 requests_per_second: int = config.TMDB_REQUESTS_PER_SECOND):
        if not api_key:
            raise TMDBError("TMDB_API_KEY is missing. Add it to .env (see .env.example).")
        self.base_url = base_url
        self.headers, self.params = {}, {}
        # v4 read access tokens are JWTs (start with "eyJ"); v3 keys are short hex strings.
        if api_key.startswith("eyJ"):
            self.headers["Authorization"] = f"Bearer {api_key}"
        else:
            self.params["api_key"] = api_key
        self.min_interval = 1.0 / max(requests_per_second, 1)
        self._next_slot = 0.0
        self._lock = threading.Lock()
        self._local = threading.local()  # one HTTP session per thread

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self.headers)
        return self._local.session

    def _throttle(self) -> None:
        """Space requests out to at most requests_per_second, across all threads."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        if slot > now:
            time.sleep(slot - now)

    def get(self, path: str, max_retries: int = 5, **params) -> dict | None:
        """GET a TMDB endpoint. Returns None on 404. Retries on 429 / 5xx / network errors."""
        for attempt in range(max_retries):
            self._throttle()
            try:
                resp = self._session().get(f"{self.base_url}{path}",
                                        params={**self.params, **params}, timeout=20)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue

            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code == 401:
                raise TMDBError("TMDB rejected the API key (401). Check TMDB_API_KEY in .env.")
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("Retry-After", 2 ** attempt)))
                continue
            if resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise TMDBError(f"TMDB {resp.status_code} on {path}: {resp.text[:200]}")
        raise TMDBError(f"TMDB request failed after {max_retries} retries: {path}")
