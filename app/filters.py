"""Hard filters from the request: language, release years, max runtime.

The LLM query rewrite fills these in (it understands "90s Bollywood", "short Korean thriller").
A few unambiguous language words are also caught without the LLM, so "hindi movie" works even
when the LLM is unavailable.
"""
import re

from pydantic import BaseModel

# TMDB original_language codes -> names (shown to the LLM, and used for matching words)
LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada",
    "mr": "Marathi", "bn": "Bengali", "pa": "Punjabi", "ko": "Korean", "ja": "Japanese",
    "zh": "Mandarin Chinese", "cn": "Cantonese", "fr": "French", "es": "Spanish", "it": "Italian",
    "de": "German", "ru": "Russian", "pt": "Portuguese", "tr": "Turkish", "th": "Thai",
    "sv": "Swedish", "da": "Danish", "no": "Norwegian", "nl": "Dutch", "pl": "Polish",
    "fa": "Persian", "ar": "Arabic", "he": "Hebrew", "id": "Indonesian",
}

# Words that clearly mean a film language. Nationality words like "French" or "German" are
# left to the LLM, because "a movie about German soldiers" is not a request for German films.
LANGUAGE_WORDS = {
    "hindi": ["hi"], "bollywood": ["hi"], "tamil": ["ta"], "kollywood": ["ta"], "telugu": ["te"],
    "tollywood": ["te"], "malayalam": ["ml"], "mollywood": ["ml"], "kannada": ["kn"],
    "sandalwood": ["kn"], "marathi": ["mr"], "bengali": ["bn"], "punjabi": ["pa"],
    "korean": ["ko"], "kdrama": ["ko"], "mandarin": ["zh"], "cantonese": ["cn"],
}


# TMDB genre names, and plain words that clearly ask for one. Genres are a soft boost, not a
# hard filter: TMDB's genre tags are incomplete (a space-mission drama may not be tagged
# Science Fiction), so untagged films can still win on how well they match the description.
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family",
          "Fantasy", "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction",
          "Thriller", "War", "Western"]
GENRE_WORDS = {
    "sci-fi": "Science Fiction", "scifi": "Science Fiction", "science fiction": "Science Fiction",
    "alien": "Science Fiction", "aliens": "Science Fiction", "time travel": "Science Fiction",
    "horror": "Horror", "comedy": "Comedy", "comedies": "Comedy", "thriller": "Thriller",
    "thrillers": "Thriller", "romance": "Romance", "romantic": "Romance", "romcom": "Romance",
    "animated": "Animation", "animation": "Animation", "documentary": "Documentary",
    "documentaries": "Documentary", "western": "Western", "westerns": "Western",
    "fantasy": "Fantasy", "mystery": "Mystery", "crime": "Crime", "war movie": "War",
    "war film": "War", "musical": "Music",
}


# Words that say "TV show" vs "movie". "show me ..." is not a request for a TV show.
TV_WORDS = {"series", "show", "shows", "tv", "sitcom", "sitcoms", "miniseries", "season", "seasons",
            "episode", "episodes", "kdrama", "netflix-series"}
MOVIE_WORDS = {"movie", "movies", "film", "films", "flick", "flicks", "cinema"}


class Filters(BaseModel):
    languages: list[str] = []       # TMDB codes, e.g. ["hi"]; empty = any
    year_from: int | None = None
    year_to: int | None = None
    max_runtime: int | None = None  # minutes
    genres: list[str] = []          # TMDB genre names; boosts ranking, never excludes
    media_type: str | None = None   # "movie" | "tv"; None = both

    def is_empty(self) -> bool:
        return not (self.languages or self.year_from or self.year_to or self.max_runtime
                    or self.media_type)

    def sql(self) -> tuple[str, list]:
        """WHERE clause + params selecting movies that pass the filters."""
        where, params = [], []
        if self.languages:
            where.append(f"original_language IN ({','.join('?' * len(self.languages))})")
            params += self.languages
        if self.year_from:
            where.append("year >= ?"); params.append(self.year_from)
        if self.year_to:
            where.append("year <= ?"); params.append(self.year_to)
        if self.max_runtime:
            where.append("runtime <= ?"); params.append(self.max_runtime)
        if self.media_type:
            where.append("media_type = ?"); params.append(self.media_type)
        return " AND ".join(where) or "1=1", params

    def describe(self) -> str:
        parts = []
        if self.media_type:
            parts.append("TV shows" if self.media_type == "tv" else "Movies")
        if self.languages:
            parts.append("/".join(LANGUAGE_NAMES.get(c, c) for c in self.languages))
        if self.year_from or self.year_to:
            parts.append(f"{self.year_from or '…'}–{self.year_to or '…'}")
        if self.max_runtime:
            parts.append(f"≤{self.max_runtime} min")
        if self.genres:
            parts.append("+".join(self.genres))
        return ", ".join(parts)


def _normalize(text: str) -> str:
    t = text.lower().replace("k-drama", "kdrama")
    return re.sub(r"\bkorean dramas?\b", "kdrama", t)   # "korean drama" means a K-drama series


def languages_in_text(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", _normalize(text))
    return list(dict.fromkeys(code for w in words for code in LANGUAGE_WORDS.get(w, [])))


def media_type_in_text(text: str) -> str | None:
    """'movie' or 'tv' when the words clearly say so; None when they say neither (or both)."""
    t = re.sub(r"\bshow me\b", " ", _normalize(text).replace("web series", "series"))
    words = set(re.findall(r"[a-z\-]+", t))
    tv, movie = bool(words & TV_WORDS), bool(words & MOVIE_WORDS)
    return "tv" if tv and not movie else "movie" if movie and not tv else None


def genres_in_text(text: str) -> list[str]:
    t = " " + re.sub(r"[^a-z\- ]", " ", text.lower()) + " "
    return list(dict.fromkeys(g for w, g in GENRE_WORDS.items() if f" {w} " in t))


def without_filter_words(text: str) -> str:
    """The query minus words the filters already cover ("hindi movie where ..." -> "where ...").
    Language and format words otherwise pull the search toward any well-known Hindi film."""
    drop = set(LANGUAGE_WORDS) | TV_WORDS | MOVIE_WORDS | {"web", "indian", "language"}
    kept = [w for w in re.split(r"\s+", _normalize(text)) if w.strip(".,!?") not in drop]
    return " ".join(kept).strip() or text


def clean(f: Filters) -> Filters:
    """Drop anything the LLM made up that the database can't use."""
    langs = [c.lower() for c in f.languages if c.lower() in LANGUAGE_NAMES]
    ok_year = lambda y: y if y and 1900 <= y <= 2100 else None
    runtime = f.max_runtime if f.max_runtime and 30 <= f.max_runtime <= 300 else None
    genres = [g for g in f.genres if g in GENRES]
    media = f.media_type if f.media_type in ("movie", "tv") else None
    return Filters(languages=langs, year_from=ok_year(f.year_from), year_to=ok_year(f.year_to),
                   max_runtime=runtime, genres=genres, media_type=media)
