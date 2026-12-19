"""Settings loaded from .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_BASE_URL = os.getenv("TMDB_BASE_URL", "https://api.themoviedb.org/3").rstrip("/")
TMDB_REQUESTS_PER_SECOND = _int("TMDB_REQUESTS_PER_SECOND", 20)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()

DB_PATH = ROOT / os.getenv("DB_PATH", "data/movies.db")
MIN_VOTE_COUNT = _int("MIN_VOTE_COUNT", 50)
MAX_MOVIES = _int("MAX_MOVIES", 50000)

DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "IN")
