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


class Filters(BaseModel):
    languages: list[str] = []       # TMDB codes, e.g. ["hi"]; empty = any
    year_from: int | None = None
    year_to: int | None = None
    max_runtime: int | None = None  # minutes
    genres: list[str] = []          # TMDB genre names; boosts ranking, never excludes

    def is_empty(self) -> bool:
        return not (self.languages or self.year_from or self.year_to or self.max_runtime)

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
        return " AND ".join(where) or "1=1", params

    def describe(self) -> str:
        parts = []
        if self.languages:
            parts.append("/".join(LANGUAGE_NAMES.get(c, c) for c in self.languages))
        if self.year_from or self.year_to:
            parts.append(f"{self.year_from or '…'}–{self.year_to or '…'}")
        if self.max_runtime:
            parts.append(f"≤{self.max_runtime} min")
        if self.genres:
            parts.append("+".join(self.genres))
        return ", ".join(parts)


def languages_in_text(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower().replace("k-drama", "kdrama"))
    return list(dict.fromkeys(code for w in words for code in LANGUAGE_WORDS.get(w, [])))


def genres_in_text(text: str) -> list[str]:
    t = " " + re.sub(r"[^a-z\- ]", " ", text.lower()) + " "
    return list(dict.fromkeys(g for w, g in GENRE_WORDS.items() if f" {w} " in t))


def clean(f: Filters) -> Filters:
    """Drop anything the LLM made up that the database can't use."""
    langs = [c.lower() for c in f.languages if c.lower() in LANGUAGE_NAMES]
    ok_year = lambda y: y if y and 1900 <= y <= 2100 else None
    runtime = f.max_runtime if f.max_runtime and 30 <= f.max_runtime <= 300 else None
    genres = [g for g in f.genres if g in GENRES]
    return Filters(languages=langs, year_from=ok_year(f.year_from), year_to=ok_year(f.year_to),
                   max_runtime=runtime, genres=genres)
