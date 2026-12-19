"""Phase 4: one LLM call picks the best 5 of the retrieved candidates and explains each pick.

The LLM may only choose from the candidate list. Its output is validated: unknown ids,
duplicates and malformed replies are dropped, and if the call fails we fall back to the
top retrieval results so the app always returns something.
"""
import json
import logging

from pydantic import BaseModel, ValidationError

from app import config

log = logging.getLogger(__name__)
TOP_N = 5

SYSTEM_PROMPT = """You help people pick a movie to watch tonight.
You get what the user is in the mood for and a numbered list of candidate movies.
Choose the 5 candidates that best fit the request, best first.

Rules:
- Choose ONLY from the candidate list, using each movie's id exactly as given. Never suggest any other movie.
- Respect explicit constraints: length ("short" means under about 100 minutes), content ("no gore",
  "family friendly"), language, era, mood. Skip candidates that break them, even popular ones.
- Prefer a close match on plot and mood over popularity.
- For each pick write one reason, at most 25 words, telling this user why it fits what they asked for.
  No spoilers. Don't start with the title.
- If fewer than 5 candidates fit, return only the ones that do."""


class Pick(BaseModel):
    id: int
    reason: str


class Picks(BaseModel):
    picks: list[Pick]


def format_candidates(candidates: list[dict]) -> str:
    """A compact text listing; keeps the prompt small (about 3k tokens for 30 movies)."""
    lines = []
    for m in candidates:
        overview = m["overview"] if len(m["overview"]) <= 350 else m["overview"][:350] + "…"
        lines.append(
            f"id={m['id']} | {m['title']} ({m['year']}) | {', '.join(m['genres'])} | "
            f"{m['runtime'] or '?'} min | rating {m['rating']:.1f} | {overview}"
        )
    return "\n".join(lines)


def build_user_message(query: str, candidates: list[dict], previous_query: str | None = None) -> str:
    request = query if not previous_query else (
        f"Earlier request: {previous_query}\nFollow-up (refines the earlier request): {query}")
    return f"What the user wants:\n{request}\n\nCandidates:\n{format_candidates(candidates)}"


def call_anthropic(user_message: str) -> Picks:
    import anthropic
    # Uses LLM_API_KEY from .env if set; otherwise the SDK's own lookup
    # (ANTHROPIC_API_KEY or an `ant auth login` profile).
    client = anthropic.Anthropic(api_key=config.LLM_API_KEY or None, timeout=30.0)
    response = client.messages.parse(
        model=config.LLM_MODEL,
        max_tokens=4000,                   # leaves room for the model's thinking plus 5 short reasons
        output_config={"effort": "low"},   # an easy ranking task: low effort keeps it fast and cheap
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
        output_format=Picks,
    )
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise ValueError(f"LLM stopped with {response.stop_reason}")
    return response.parsed_output


def call_openai_compatible(user_message: str) -> Picks:
    """For non-Claude providers with an OpenAI-style API (Groq, OpenRouter, ...)."""
    import requests
    resp = requests.post(
        f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json={"model": config.LLM_MODEL, "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": SYSTEM_PROMPT + '\nReply with JSON: '
                            '{"picks": [{"id": <id>, "reason": "<reason>"}]}'},
                           {"role": "user", "content": user_message}]},
        timeout=30,
    )
    resp.raise_for_status()
    return Picks.model_validate_json(resp.json()["choices"][0]["message"]["content"])


def call_llm(user_message: str) -> Picks:
    if config.LLM_PROVIDER == "anthropic":
        return call_anthropic(user_message)
    if config.LLM_PROVIDER in ("openai", "openai_compatible"):
        return call_openai_compatible(user_message)
    raise ValueError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}")


def validate_picks(picks: Picks, candidates: list[dict]) -> list[dict]:
    """Keep only picks whose id is in the candidate list, without duplicates, max 5."""
    by_id = {m["id"]: m for m in candidates}
    chosen, seen = [], set()
    for p in picks.picks:
        if p.id not in by_id:
            log.warning("LLM picked id %s, which is not a candidate; dropped", p.id)
            continue
        if p.id in seen or not p.reason.strip():
            continue
        seen.add(p.id)
        chosen.append({**by_id[p.id], "reason": p.reason.strip()})
        if len(chosen) == TOP_N:
            break
    return chosen


def rerank(query: str, candidates: list[dict], previous_query: str | None = None) -> dict:
    """Returns {"movies": [...5 with "reason"...], "llm_used": bool, "error": str | None}."""
    if not candidates:
        return {"movies": [], "llm_used": False, "error": None}
    try:
        picks = call_llm(build_user_message(query, candidates, previous_query))
        movies = validate_picks(picks, candidates)
        if movies:
            return {"movies": movies, "llm_used": True, "error": None}
        error = "LLM returned no valid picks"
    except (ValidationError, json.JSONDecodeError, ValueError, KeyError) as e:
        error = f"Malformed LLM reply: {e}"
    except Exception as e:  # network / auth / rate limit / provider errors
        error = f"LLM call failed: {type(e).__name__}: {e}"
    log.warning("Falling back to retrieval order: %s", error)
    fallback = [{**m, "reason": None} for m in candidates[:TOP_N]]
    return {"movies": fallback, "llm_used": False, "error": error}
