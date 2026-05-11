"""
FastAPI app exposing the retrieval service.

Endpoints:
  POST /ingest        — add a single item
  POST /ingest/batch  — add many items
  POST /search        — retrieve top-k similar items
  GET  /stats         — index size etc.
  GET  /health        — liveness probe

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from service import RetrievalService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# Single service instance loaded once at startup — the embedding model is
# expensive to load, so we definitely don't want it per-request.
service: Optional[RetrievalService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logger.info("Initializing RetrievalService...")
    service = RetrievalService(data_dir="./data")
    logger.info("Ready. %s", service.stats())
    yield
    logger.info("Persisting index before shutdown...")
    service.persist()


app = FastAPI(
    title="Recall",
    description="Semantic search in a box — embeddings + retrieval over user-supplied text.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------- #
# Schemas
# ---------------------------------------------------------------------- #
class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to embed and store.")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Arbitrary JSON metadata stored alongside the vector."
    )
    user_id: Optional[str] = Field(
        default=None, description="Owner id, enables per-user search filtering."
    )


class BatchIngestRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)
    metadatas: Optional[List[Dict[str, Any]]] = None
    user_ids: Optional[List[Optional[str]]] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=100)
    user_id: Optional[str] = None


class SearchHit(BaseModel):
    id: int
    text: str
    score: float
    metadata: Dict[str, Any]
    user_id: Optional[str]
    created_at: str


# ---------------------------------------------------------------------- #
# Endpoints
# ---------------------------------------------------------------------- #
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    return service.stats()


@app.post("/ingest")
async def ingest(req: IngestRequest):
    try:
        return service.ingest(req.text, metadata=req.metadata, user_id=req.user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/batch")
async def ingest_batch(req: BatchIngestRequest):
    if req.metadatas and len(req.metadatas) != len(req.texts):
        raise HTTPException(400, "metadatas length must match texts")
    if req.user_ids and len(req.user_ids) != len(req.texts):
        raise HTTPException(400, "user_ids length must match texts")
    ids = service.ingest_batch(
        req.texts, metadatas=req.metadatas, user_ids=req.user_ids
    )
    return {"ids": ids, "count": len(ids)}


@app.post("/search", response_model=List[SearchHit])
async def search(req: SearchRequest):
    try:
        return service.search(req.query, k=req.k, user_id=req.user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/persist")
async def persist():
    """Manually flush the FAISS index to disk. Useful before scheduled shutdowns."""
    service.persist()
    return {"status": "saved", **service.stats()}
