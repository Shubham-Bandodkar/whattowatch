# WhatToWatch: FastAPI app with the ONNX embedding model and the prebuilt index baked in.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache \
    DB_PATH=data/movies.db \
    MALLOC_ARENA_MAX=2

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
# Download the embedding model at build time, so starts are fast and need no network
RUN python -c "from app.embeddings import get_model; get_model()"

# Titles + vectors made by: python -m scripts.export_deploy_data
COPY deploy/data ./data
# Wikipedia plots ship xz-compressed and without their keyword index; unpack and index them here
RUN python -c "from app.plots import unpack; unpack()"

# Render (and most hosts) pass the port in $PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
