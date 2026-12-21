"""Before searching, one small LLM call turns the user's words into a better search.

It returns a synopsis-style description (expanding names, spelling variants, era, setting)
for the embedding search, plus any specific movie titles the request points to. Guessed
titles are only used if they exist in our database (see app/titles.py).
"""
import logging

from pydantic import BaseModel

from app import config
from app.filters import GENRES, LANGUAGE_NAMES, Filters, clean, genres_in_text, languages_in_text, media_type_in_text
from app.keywords import keywords_in_text
from app.llm import call_json

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You turn a movie request into search input for a movie database.

Return:
- search_text: 1-3 sentences written like a movie synopsis that would match the request.
  For "like X but Y" ("like Dangal but cricket"), describe a title with X's story and feel,
  changed by Y; in titles, suggest real titles that fit that mix, not X itself.
  Spell out what the request implies: who the characters are, setting, era, mood, key ideas
  in plain words (e.g. "came out of an action game" -> "a video game villain comes to life").
  Describe only the story: leave out the language, country and "movie/series" words, because
  those are handled by filters.
  Expand names and nicknames (e.g. "SRK" -> Shah Rukh Khan) and include common spelling
  variants of names (e.g. Ashoka / Asoka).
- titles: up to 5 real movie titles with year, like "Asoka (2001)", ONLY when the request names
  a specific movie, asks for movies like a named movie, or clearly points to specific films
  (a real person's biopic, a named character, an actor's known role), OR describes a specific,
  memorable scene or plot detail of one film the user is trying to remember ("the movie where a
  man is hit by a train and only his shoes are left"). In that case name the films you think it
  is, best guess first. For a general mood or genre description, return an empty list.
- remembering: true if the user is trying to identify ONE specific film or show they half
  remember from a scene, character or plot detail ("the movie where...", "a man on a bench
  telling strangers his life story"), even if you can't name it; false for general requests
  ("a feel-good movie", "thrillers set in Mumbai").
- keywords: 1-4 TMDB-style plot keywords, lowercase, the way TMDB tags films: "video game",
  "time travel", "serial killer", "heist", "wrestling", "zombie", "based on true story".
  Only concrete story ideas from the request, never genres, moods or languages.
- filters: only what the user clearly asks for, otherwise leave empty/null.
  languages: original-language codes from this list: {langs}. "Bollywood" or "Hindi" -> ["hi"],
  "Indian" (as a film language) -> ["hi", "ta", "te", "ml", "kn"], "Korean thriller" -> ["ko"].
  Don't set a language just because the story is set somewhere ("a movie about German soldiers").
  year_from / year_to: "90s" -> 1990 / 1999, "recent" -> 2018 / null, "old classic" -> null / 1980.
  max_runtime in minutes: "short" -> 100.
  genres: TMDB genres the user clearly asks for, from: """ + ", ".join(GENRES) + """.
  "sci-fi" or "aliens" -> ["Science Fiction"], "scary" -> ["Horror"], "funny" -> ["Comedy"].
  Leave empty when only a plot is described.
  media_type: "tv" if they want a TV show/series/web series, "movie" if they want a movie/film,
  null if they don't say.""".replace("{langs}", ", ".join(f"{c}={n}" for c, n in LANGUAGE_NAMES.items()))


class Rewrite(BaseModel):
    search_text: str
    titles: list[str]
    remembering: bool = False
    keywords: list[str] = []
    filters: Filters = Filters()


def rewrite(query: str) -> Rewrite:
    """Never fails: on any error, searches with the user's own words."""
    try:
        # Fast model + short timeout: if this step is slow we fall back to the plain query
        r = call_json(SYSTEM_PROMPT, query, Rewrite, max_tokens=2000,
                      model=config.LLM_FAST_MODEL or None, timeout=8)
        r = Rewrite(search_text=r.search_text.strip() or query, titles=r.titles[:5], remembering=r.remembering,
                    keywords=[k.strip().lower() for k in r.keywords if k.strip()][:4],
                    filters=clean(r.filters))
    except Exception as e:
        log.warning("Query rewrite failed, using the original query: %s", e)
        r = Rewrite(search_text=query, titles=[])
    # Clear language words ("hindi", "bollywood", "korean") always count, LLM or not
    extra = [c for c in languages_in_text(query) if c not in r.filters.languages]
    r.filters.languages += extra
    r.filters.genres += [g for g in genres_in_text(query) if g not in r.filters.genres]
    r.filters.media_type = media_type_in_text(query) or r.filters.media_type
    # Multi-word TMDB keywords typed in the query ("time travel") count without the LLM too
    r.keywords += [k for k in keywords_in_text(query) if k not in r.keywords]
    return r


IDENTIFY_PROMPT = """The user is trying to remember a specific movie or TV show from a scene, character
or plot detail. Name the real titles it could be, best guess first, as "Title (Year)", up to 5.
Only name titles you actually know contain that scene or detail. If you don't know, return an
empty list."""


class Identified(BaseModel):
    titles: list[str]


def identify(query: str) -> list[str]:
    """Second chance for "what's that movie" searches: the main (bigger) model names the film
    from memory. Used only when the normal search found nothing that fits. Never fails."""
    try:
        return call_json(IDENTIFY_PROMPT, query, Identified, max_tokens=1500, timeout=10).titles[:5]
    except Exception as e:
        log.warning("Identify failed: %s", e)
        return []
