"""FastAPI app. For now: a simple test page over the retrieval step (no LLM yet)."""
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from app import config
from app.rerank import rerank
from app.retrieval import load_index, search

app = FastAPI(title="WhatToWatch")
STATIC = config.ROOT / "app" / "static"


@app.on_event("startup")
def warm_up():
    load_index()
    search("warm up", top_k=1)  # loads the embedding model so the first real search is fast


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/search")
def api_search(q: str = Query(..., min_length=3, max_length=500), k: int = Query(30, ge=1, le=50)):
    try:
        return {"query": q, "results": search(q, top_k=k)}
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")


@app.get("/api/recommend")
def api_recommend(q: str = Query(..., min_length=3, max_length=500),
                  previous: str | None = Query(None, max_length=500)):
    """Retrieval + LLM rerank: the final 5 with a reason each (Phase 6 will make this POST /recommend)."""
    search_text = f"{previous}. {q}" if previous else q
    try:
        candidates = search(search_text, top_k=30)
    except FileNotFoundError:
        raise HTTPException(503, "Index not built yet. Run: python -m scripts.build_index")
    return {"query": q, **rerank(q, candidates, previous)}
