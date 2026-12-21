""""Like X but Y" searches: "like Dangal but cricket", "similar to Money Heist but Indian".

Explicit "like ..." / "similar to ..." requests whose X is a real title in the database are
treated this way, and so is a bare "X but Y" when X is a full title of two or more words
("laal singh chaddha but english"). One-word titles need "like": "dark but funny" is a mood,
not the series Dark. Everything else goes through the normal search unchanged.
"""
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from app.titles import _catalog, exact_title, normalize

LEAD = re.compile(r"^\s*(?:(?:show me|find me|i want|suggest|recommend)\s+)?"
                  r"(?:(?:a|an|some|any)\s+)?(?:something|anything|movies?|films?|shows?|series|"
                  r"web series|tv shows?|one)?\s*(?:just\s+)?(?:like|similar to)\s+(?P<rest>.+)$", re.I)
TWIST = re.compile(r"\s*,?\s+(?:but|except|only|with|and|set in)\s+", re.I)
BARE = re.compile(r"^(?P<x>.+?)\s*,?\s+but\s+(?P<y>.+)$", re.I)
FULL_TITLE_SCORE = 88    # X must be (nearly) the whole title: "harry potter" alone is not one


@dataclass
class LikeBut:
    movie_id: int
    twist: str        # "" for a plain "like X"


def parse(query: str) -> LikeBut | None:
    query = query.strip().rstrip(".!?")
    m = LEAD.match(query)
    if not m:
        bare = BARE.match(query)
        if bare and len(normalize(bare.group("x")).split()) >= 2:
            movie_id = _full_title(bare.group("x"))
            if movie_id is not None:
                return LikeBut(movie_id, bare.group("y").strip(" ,"))
        return None
    rest = m.group("rest").strip()
    # Try the longest X first, so titles with "and"/"with" in them still match
    # ("like harry potter and the goblet of fire but darker").
    cuts = [(c.start(), c.end()) for c in TWIST.finditer(rest)][::-1] + [(len(rest), len(rest))]
    for start, end in sorted(cuts, key=lambda c: -c[0]):
        x, twist = rest[:start].strip(" ,"), rest[end:].strip(" ,")
        if len(x) < 2:
            continue
        movie_id = _full_title(x)
        if movie_id is not None:
            return LikeBut(movie_id, twist)
    return None


def _full_title(text: str) -> int | None:
    """The best-known title the text names in full (not just its start)."""
    ids, titles, *_ = _catalog()
    position = {mid: i for i, mid in enumerate(ids)}
    wanted = normalize(text)
    for mid in exact_title(text):
        t = titles[position[mid]]
        if fuzz.ratio(wanted, t) >= FULL_TITLE_SCORE or fuzz.ratio(wanted, re.sub(r"^the ", "", t)) >= FULL_TITLE_SCORE:
            return mid
    return None
