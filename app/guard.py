"""Protection for a public site: per-visitor rate limits and a site-wide daily LLM budget.

Every AI search makes two LLM calls (understanding + picking). Without limits, one script or
one busy day could use up the free Groq quota, and AI picks would stop for everyone.
"""
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request

from app import cache, config


class LLMBudgetExceeded(RuntimeError):
    """The site used today's LLM calls. Callers fall back to plain search results."""


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def llm_calls_today() -> int:
    return cache.counter(f"llm_calls:{_today()}")


def spend_llm_call() -> None:
    """Count one LLM call; refuse once today's cap is reached (the counter resets at 00:00 UTC)."""
    if config.LLM_DAILY_CAP <= 0:
        return
    if llm_calls_today() >= config.LLM_DAILY_CAP:
        raise LLMBudgetExceeded(f"Daily AI limit of {config.LLM_DAILY_CAP} calls reached")
    cache.incr(f"llm_calls:{_today()}")


def client_ip(request: Request) -> str:
    """The visitor's address. Render and most hosts put it first in X-Forwarded-For."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


class RateLimiter:
    """Sliding-window limits per visitor, kept in memory (resets when the server restarts)."""

    def __init__(self, per_minute: int, per_day: int):
        self.limits = [(60, per_minute), (86400, per_day)]
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.time()
        with self.lock:
            hits = self.hits[key]
            while hits and hits[0] < now - 86400:
                hits.popleft()
            for window, limit in self.limits:
                if limit > 0 and sum(1 for t in hits if t > now - window) >= limit:
                    wait = int(min(t for t in hits if t > now - window) + window - now) + 1
                    msg = (f"You're searching quickly. Try again in {wait} seconds." if window == 60 else
                           "You've reached today's limit of AI searches. Browse 30 still works, "
                           "or come back tomorrow.")
                    raise HTTPException(429, msg, headers={"Retry-After": str(wait)})
            hits.append(now)
            if len(self.hits) > 10000:          # forget idle visitors so memory stays small
                for k in [k for k, v in self.hits.items() if not v or v[-1] < now - 86400]:
                    del self.hits[k]


ai_limiter = RateLimiter(config.AI_SEARCHES_PER_MINUTE, config.AI_SEARCHES_PER_DAY)
search_limiter = RateLimiter(config.SEARCHES_PER_MINUTE, 0)
suggest_limiter = RateLimiter(config.SUGGESTIONS_PER_MINUTE, 0)   # one call per pause in typing
