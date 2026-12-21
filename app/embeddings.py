"""The local embedding model (BAAI/bge-small-en-v1.5), shared by the index builder and retrieval.

It runs through ONNX Runtime instead of torch: the same model file and the same vectors
(cosine 1.0000 against sentence-transformers), but about 1 GB less memory and a much
smaller install, so the app fits on small, cheap servers.
"""
import json
import os
from functools import lru_cache

import numpy as np

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# bge models retrieve better when the *query* (not the documents) gets this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: " if "bge" in MODEL_NAME else ""
MAX_TOKENS = 512


@lru_cache(maxsize=1)
def get_model():
    """(tokenizer, onnx session). Downloaded from Hugging Face once, then read from the local cache."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def download(name):
        try:
            return hf_hub_download(MODEL_NAME, name, local_files_only=True)  # no network if cached
        except Exception:
            return hf_hub_download(MODEL_NAME, name)

    tokenizer = Tokenizer.from_file(download("tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False   # frees memory between queries (the app runs in ~512 MB)
    session = ort.InferenceSession(download("onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def _encode(texts: list[str]) -> np.ndarray:
    tokenizer, session = get_model()
    encoded = tokenizer.encode_batch(texts)
    ids = np.array([e.ids for e in encoded], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    out = session.run(None, {"input_ids": ids, "attention_mask": mask,
                             "token_type_ids": np.zeros_like(ids)})[0]
    cls = out[:, 0]                                   # bge uses the [CLS] token as the sentence vector
    return (cls / np.linalg.norm(cls, axis=1, keepdims=True)).astype("float32")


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
    from tqdm import tqdm
    # Batch texts of similar length together: each batch is padded to its longest text,
    # so this roughly halves the work. Results are put back in the original order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.empty((len(texts), 0), dtype="float32")
    parts = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Batches", disable=not show_progress):
        parts.append(_encode([texts[i] for i in order[start:start + batch_size]]))
    if not parts:
        return out
    vectors = np.empty((len(texts), parts[0].shape[1]), dtype="float32")
    vectors[order] = np.vstack(parts)
    return vectors


@lru_cache(maxsize=32)
def _embed_query(text: str) -> np.ndarray:
    return _encode([QUERY_PREFIX + text])


def embed_query(text: str) -> np.ndarray:
    # Cached: one search embeds the same text for the movie search and the plot passages
    return _embed_query(text).copy()
