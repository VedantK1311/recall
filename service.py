"""
Service layer.

Sits between the API and the storage/embedder. Responsibilities:
  - input validation & light preprocessing
  - turn requests into embeddings
  - call the vector store
  - shape the response

Keeping this separate from the FastAPI handlers means we can reuse it from
a CLI, a batch job, or unit tests without spinning up a web server.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from embedder import Embedder
from vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievalService:
    def __init__(self, data_dir: str = "./data"):
        self.embedder = Embedder()
        self.store = VectorStore(dim=self.embedder.dim, data_dir=data_dir)

    # ---- ingest ------------------------------------------------------ #
    def ingest(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        text = (text or "").strip()
        if not text:
            raise ValueError("text must be non-empty")

        vec = self.embedder.encode_one(text)
        item_id = self.store.add(text, vec, metadata=metadata, user_id=user_id)
        return {"id": item_id, "text": text, "user_id": user_id}

    def ingest_batch(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        user_ids: Optional[List[Optional[str]]] = None,
    ) -> List[int]:
        texts = [t.strip() for t in texts if t and t.strip()]
        if not texts:
            return []
        vecs = self.embedder.encode(texts)
        return self.store.add_batch(texts, vecs, metadatas=metadatas, user_ids=user_ids)

    # ---- search ------------------------------------------------------ #
    def search(
        self,
        query: str,
        k: int = 5,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            raise ValueError("query must be non-empty")
        qvec = self.embedder.encode_one(query)
        return self.store.search(qvec, k=k, user_id=user_id)

    # ---- admin ------------------------------------------------------- #
    def stats(self) -> Dict[str, Any]:
        return {
            "total_items": self.store.count(),
            "embedding_dim": self.embedder.dim,
        }

    def persist(self) -> None:
        self.store.save()
