"""Remake links (Laal Singh Chaddha <- Forrest Gump), from app/data/remakes.json.

Made by scripts/import_remakes.py. Used to show a title's remakes and original first after a
title search, to put the original on top for "Laal Singh Chaddha but English", to tell the
LLM which candidates are remakes, and for "remakes of X" / "Hindi remakes of English films".
"""
import json
import re
from collections import defaultdict
from functools import lru_cache

from app import config
from app.filters import LANGUAGE_NAMES

PATH = config.ROOT / "app" / "data" / "remakes.json"


@lru_cache(maxsize=1)
def _links() -> tuple[dict, dict]:
    """(original id -> its remakes, remake id -> its originals)."""
    remakes, originals = defaultdict(list), defaultdict(list)
    if PATH.exists():
        for link in json.loads(PATH.read_text()):
            remakes[link["original"]].append(link["remake"])
            originals[link["remake"]].append(link["original"])
    return remakes, originals


def related(movie_id: int) -> list[tuple[int, str, int]]:
    """Titles linked to this one, as (id, kind, via): its originals first ("original"), then
    its remakes ("remake"), then other remakes of its original ("remake" via that original):
    Laal Singh Chaddha -> Forrest Gump -> any other remake of Forrest Gump."""
    remakes, originals = _links()
    out, seen = [], {movie_id}
    for o in originals.get(movie_id, []):
        if o not in seen:
            out.append((o, "original", movie_id)); seen.add(o)
    for r in remakes.get(movie_id, []):
        if r not in seen:
            out.append((r, "remake", movie_id)); seen.add(r)
    for o in originals.get(movie_id, []):
        for r in remakes.get(o, []):
            if r not in seen:
                out.append((r, "remake", o)); seen.add(r)
    return out


def relation_note(m: dict, kind: str, via: dict) -> str:
    """'Hindi remake of Forrest Gump (1994)' or 'The original film, remade as Laal Singh Chaddha (2022)'."""
    if kind == "original":
        return f"The original film, remade as {via['title']} ({via['year']})"
    lang = LANGUAGE_NAMES.get(m.get("language"))
    return f"{lang + ' remake' if lang else 'Remake'} of {via['title']} ({via['year']})"


# "remakes of drishyam", "drishyam remake", "original of kabir singh", "laal singh chaddha original"
REMAKE_QUERY = re.compile(r"^\s*(?:(?:all|the|any)\s+)?(?:(?:remakes?|original(?:\s+version)?)\s+of\s+(?P<x1>.+)|"
                          r"(?P<x2>.+?)\s+(?:remakes?|original(?:\s+(?:movie|film|version))?))\s*$", re.I)


def remake_query_title(query: str) -> str | None:
    """The title in a 'remakes of X' / 'X original' query, or None."""
    m = REMAKE_QUERY.match(query.strip().rstrip("?.!"))
    return (m.group("x1") or m.group("x2")).strip() if m else None
