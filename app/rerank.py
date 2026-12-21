"""Phase 4: one LLM call picks the best 5 of the retrieved candidates and explains each pick.

The LLM may only choose from the candidate list. Its output is validated: unknown ids,
duplicates and malformed replies are dropped, and if the call fails we fall back to the
top retrieval results so the app always returns something.
"""
import json
import logging
from typing import Literal

from pydantic import BaseModel, ValidationError

from app.filters import LANGUAGE_NAMES
from app.llm import call_json

log = logging.getLogger(__name__)
TOP_N = 5
BACKUPS = 5       # extra ranked picks kept for the "Not this" button
MAX_LOOSE = 3     # loose fits are shown (labelled) only when there are fewer than 3 strong ones

SYSTEM_PROMPT = """You help people pick a movie or TV show to watch tonight.
You get what the user is in the mood for and a list of candidates (movies and/or TV series).
Choose up to 10 candidates that fit the request, best first. The first 5 are shown; the rest
are backups, shown one at a time when the user says "not this" to a pick.

Rules:
- Choose ONLY from the candidate list, using each candidate's id exactly as given (ids can be
  negative). Never suggest anything else.
- If the user asks for a series/show, pick TV series; if they ask for a movie/film, pick movies.
- Respect explicit constraints: length ("short" means under about 100 minutes), content ("no gore",
  "family friendly"), language, era, mood. Skip candidates that break them, even popular ones.
- Prefer a close match on plot and mood over popularity.
- A NOTE saying a candidate is a remake or the original of a title the user named means it is
  that title in another version: for "X but <language>", it is the best pick.
- A PLOT PASSAGE is the part of the film's full plot (from Wikipedia) that shares words with
  the request. When the user describes a scene, judge by it: a passage that shows that scene
  makes the film a strong pick even if the overview doesn't mention it.
- A NOTE saying the query step named a candidate means the user may be describing that film.
  If you know it has the scene or detail described, pick it first as "strong", even when its
  overview doesn't mention that detail.
- For each pick write one reason, at most 25 words, telling this user why it fits what they asked for.
  No spoilers. Don't start with the title.
- Mark each pick's match:
  "strong" = it has what the request is really about (the plot idea, character, premise or
  setting asked for), as its overview shows.
  "loose" = it only shares genre, mood or language, without the core idea.
  Judge from the overview, not from what you'd like to be true. Never stretch a reason to make
  a loose pick sound like it fits ("feels like a video game boss" is loose).
- Put all strong picks first, then loose ones. If nothing fits at all, return an empty list."""


class Pick(BaseModel):
    id: int
    reason: str
    match: Literal["strong", "loose"] = "strong"


class Picks(BaseModel):
    picks: list[Pick]


def _kind(m: dict) -> str:
    if m.get("media_type") == "tv":
        seasons = m.get("seasons")
        return f"TV series, {seasons} season{'s' if seasons != 1 else ''}" if seasons else "TV series"
    return f"movie, {m['runtime'] or '?'} min"


PASSAGE_CHARS = 320   # longest plot passage shown to the LLM


def format_candidates(candidates: list[dict]) -> str:
    """A compact text listing; keeps the prompt small (about 3k tokens for 30 movies)."""
    lines = []
    for m in candidates:
        overview = m["overview"] if len(m["overview"]) <= 350 else m["overview"][:350] + "…"
        passage = m.get("passage") or ""
        if len(passage) > PASSAGE_CHARS:   # keeps the prompt within Groq's free per-minute token limit
            passage = passage[:PASSAGE_CHARS].rsplit(" ", 1)[0] + "…"
        lines.append(
            f"id={m['id']} | {m['title']} ({m['year']}) | {', '.join(m['genres'])} | "
            f"{LANGUAGE_NAMES.get(m.get('language'), m.get('language') or '?')} | "
            f"{_kind(m)} | rating {m['rating']:.1f} | "
            + (f"NOTE: {m['note']} | " if m.get("note") else "") + overview
            + (f" | PLOT PASSAGE: {passage}" if passage else "")
        )
    return "\n".join(lines)


def build_user_message(query: str, candidates: list[dict], previous_query: str | None = None) -> str:
    request = query if not previous_query else (
        f"Earlier request: {previous_query}\nFollow-up (refines the earlier request): {query}")
    return f"What the user wants:\n{request}\n\nCandidates:\n{format_candidates(candidates)}"


def call_llm(user_message: str) -> Picks:
    return call_json(SYSTEM_PROMPT, user_message, Picks, timeout=20)


def validate_picks(picks: Picks, candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep only picks whose id is in the candidate list, without duplicates.
    Returns (shown, backups): up to 5 shown, strong first, with loose ones only filling in when
    there are fewer than 3 strong; the remaining valid picks, best first, become backups."""
    by_id = {m["id"]: m for m in candidates}
    strong, loose, seen = [], [], set()
    for p in picks.picks:
        if p.id not in by_id:
            log.warning("LLM picked id %s, which is not a candidate; dropped", p.id)
            continue
        if p.id in seen or not p.reason.strip():
            continue
        seen.add(p.id)
        (strong if p.match == "strong" else loose).append(
            {**by_id[p.id], "reason": p.reason.strip(), "match": p.match})
    shown = strong[:TOP_N]
    if len(shown) < 3:
        shown += loose[:min(MAX_LOOSE, TOP_N - len(shown))]
    shown_ids = {m["id"] for m in shown}
    backups = [m for m in strong + loose if m["id"] not in shown_ids][:BACKUPS]
    return shown, backups


def rerank(query: str, candidates: list[dict], previous_query: str | None = None) -> dict:
    """Returns {"movies": [...5 with "reason"...], "backups": [...], "llm_used": bool, "error": str | None}."""
    if not candidates:
        return {"movies": [], "backups": [], "llm_used": False, "error": None}
    try:
        picks = call_llm(build_user_message(query, candidates, previous_query))
        movies, backups = validate_picks(picks, candidates)
        if movies or not picks.picks:   # an empty list means the LLM found nothing that fits
            return {"movies": movies, "backups": backups, "llm_used": True, "error": None}
        error = "LLM returned no valid picks"
    except (ValidationError, json.JSONDecodeError, ValueError, KeyError) as e:
        error = f"Malformed LLM reply: {e}"
    except Exception as e:  # network / auth / rate limit / provider errors
        error = f"LLM call failed: {type(e).__name__}: {e}"
    log.warning("Falling back to retrieval order: %s", error)
    fallback = [{**m, "reason": None} for m in candidates[:TOP_N + BACKUPS]]
    return {"movies": fallback[:TOP_N], "backups": fallback[TOP_N:], "llm_used": False, "error": error}
