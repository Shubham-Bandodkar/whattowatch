"""Minimal TMDB API client with rate limiting and retries."""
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
        self.session = requests.Session()
        self.params = {}
        # v4 read access tokens are JWTs (start with "eyJ"); v3 keys are short hex strings.
        if api_key.startswith("eyJ"):
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        else:
            self.params["api_key"] = api_key
        self.min_interval = 1.0 / max(requests_per_second, 1)
        self._last_call = 0.0

    def get(self, path: str, max_retries: int = 5, **params) -> dict | None:
        """GET a TMDB endpoint. Returns None on 404. Retries on 429 / 5xx / network errors."""
        for attempt in range(max_retries):
            # Simple client-side throttle
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

            try:
                resp = self.session.get(f"{self.base_url}{path}",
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
