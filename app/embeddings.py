"""Local sentence-transformers model, shared by the index builder and retrieval."""
import json
import os
from functools import lru_cache

import numpy as np

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# bge models retrieve better when the *query* (not the documents) gets this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: " if "bge" in MODEL_NAME else ""


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer  # slow import, only when needed
    try:
        # Use the downloaded copy without contacting Hugging Face (faster, no rate limits)
        return SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(MODEL_NAME, device="cpu")  # first run: download it


def movie_text(row) -> str:
    """The one string we embed per movie: tagline, genres, keywords, overview.

    The title is left out on purpose (Phase 3 tuning): users describe plots, not titles, and
    title words matched too literally ("friends" pulled in "Friend Request" and "#AMFAD: All
    My Friends Are Dead" above The Cabin in the Woods). Without it, the hard sample queries
    moved up a lot (Cabin #26 -> #3, Dangal #24 -> #9).
    """
    parts = []
    if row["media_type"] == "tv":   # lets "a series about ..." lean towards shows
        parts.append("TV series.")
    if row["tagline"]:
        parts.append(row["tagline"])
    genres = json.loads(row["genres"] or "[]")
    if genres:
        parts.append("Genres: " + ", ".join(genres) + ".")
    keywords = json.loads(row["keywords"] or "[]")
    if keywords:
        parts.append("Keywords: " + ", ".join(keywords) + ".")
    parts.append(row["overview"])
    return " ".join(parts)


def embed_documents(texts: list[str], batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
    return get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=show_progress, convert_to_numpy=True).astype("float32")


def embed_query(text: str) -> np.ndarray:
    return get_model().encode([QUERY_PREFIX + text], normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")
