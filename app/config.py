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
# How long reasoning models (e.g. gpt-oss on Groq) think before answering: low | medium | high.
# Our tasks are simple, so "low" is several times faster with the same picks.
# Optional smaller, faster model for the query-understanding step (e.g. openai/gpt-oss-20b on Groq).
# Empty = use LLM_MODEL for both steps.
LLM_FAST_MODEL = os.getenv("LLM_FAST_MODEL", "").strip()
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip()

DB_PATH = ROOT / os.getenv("DB_PATH", "data/movies.db")
MIN_VOTE_COUNT = _int("MIN_VOTE_COUNT", 50)
MAX_MOVIES = _int("MAX_MOVIES", 50000)

DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "IN")

# Phase 6: limits for a public site. 0 turns a limit off.
CACHE_PATH = ROOT / os.getenv("CACHE_PATH", "data/cache.db")
PLOTS_PATH = ROOT / os.getenv("PLOTS_PATH", "data/plots.db")
# Vectors of plot passages (scripts/embed_passages.py), for well-known titles
PASSAGE_VECTORS_PATH = ROOT / os.getenv("PASSAGE_VECTORS_PATH", "data/passage_vectors.npy")
PASSAGE_INDEX_PATH = ROOT / os.getenv("PASSAGE_INDEX_PATH", "data/passage_index.npy")   # Wikipedia plots (scripts.import_plots)
AI_SEARCHES_PER_MINUTE = _int("AI_SEARCHES_PER_MINUTE", 10)   # per visitor
SUGGESTIONS_PER_MINUTE = _int("SUGGESTIONS_PER_MINUTE", 180)   # per visitor, search-box suggestions
AI_SEARCHES_PER_DAY = _int("AI_SEARCHES_PER_DAY", 100)        # per visitor
SEARCHES_PER_MINUTE = _int("SEARCHES_PER_MINUTE", 60)         # per visitor, Browse 30 (no LLM)
LLM_DAILY_CAP = _int("LLM_DAILY_CAP", 2000)                   # LLM calls per day, whole site
ANSWER_CACHE_DAYS = _int("ANSWER_CACHE_DAYS", 7)
PROVIDER_CACHE_HOURS = _int("PROVIDER_CACHE_HOURS", 24)
MAX_QUERY_LENGTH = 300
