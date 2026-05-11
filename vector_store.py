"""
Vector store backed by FAISS + SQLite.

- FAISS holds the dense vectors and does the heavy ANN lifting.
- SQLite holds the original text + arbitrary metadata, keyed by the same
  integer id used inside FAISS.

We chose IndexFlatIP (exact inner-product search). For <1M vectors this is
fast enough on CPU and gives exact results. For larger scale we'd swap to
IndexIVFPQ or IndexHNSWFlat — the interface here would not change.

Persistence: both stores are saved/loaded so the service survives restarts.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """Stores embeddings + metadata and retrieves the top-k most similar items."""

    def __init__(self, dim: int, data_dir: str = "./data"):
        self.dim = dim
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self.index_path = os.path.join(data_dir, "vectors.faiss")
        self.db_path = os.path.join(data_dir, "metadata.sqlite")

        # Lock guards concurrent writes. FAISS IndexFlatIP reads are thread-safe,
        # but add() is not — and we want add+sqlite-insert to be atomic together.
        self._lock = threading.Lock()

        self.index = self._load_or_create_index()
        self.conn = self._init_sqlite()

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def _load_or_create_index(self) -> faiss.Index:
        if os.path.exists(self.index_path):
            logger.info("Loading existing FAISS index from %s", self.index_path)
            return faiss.read_index(self.index_path)
        logger.info("Creating new FAISS IndexFlatIP, dim=%d", self.dim)
        # IndexFlatIP = exact inner-product. With normalized vectors this is cosine sim.
        # IndexIDMap2 lets us assign our own int ids instead of auto-incrementing.
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _init_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS items (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                text       TEXT    NOT NULL,
                metadata   TEXT,            -- JSON blob
                user_id    TEXT,            -- optional, indexed for filtering
                created_at TEXT    NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON items(user_id)")
        conn.commit()
        return conn

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #
    def add(
        self,
        text: str,
        vector: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """
        Add one item. Returns the assigned integer id.

        The same id is used in both FAISS and SQLite, so a FAISS hit can
        always be hydrated with its original text + metadata.
        """
        if vector.shape != (self.dim,):
            raise ValueError(f"vector shape {vector.shape} != ({self.dim},)")

        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO items (text, metadata, user_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    text,
                    json.dumps(metadata or {}),
                    user_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            item_id = cur.lastrowid
            self.conn.commit()

            # FAISS expects float32 2D array + int64 id array
            vec = vector.reshape(1, -1).astype(np.float32)
            ids = np.array([item_id], dtype=np.int64)
            self.index.add_with_ids(vec, ids)

        return item_id

    def add_batch(
        self,
        texts: List[str],
        vectors: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        user_ids: Optional[List[Optional[str]]] = None,
    ) -> List[int]:
        """Batched insert. Single FAISS call + single SQLite transaction."""
        n = len(texts)
        if vectors.shape != (n, self.dim):
            raise ValueError(f"vectors shape {vectors.shape} != ({n}, {self.dim})")
        metadatas = metadatas or [{}] * n
        user_ids = user_ids or [None] * n

        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            ids: List[int] = []
            for text, meta, uid in zip(texts, metadatas, user_ids):
                cur = self.conn.execute(
                    "INSERT INTO items (text, metadata, user_id, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (text, json.dumps(meta), uid, now),
                )
                ids.append(cur.lastrowid)
            self.conn.commit()

            self.index.add_with_ids(
                vectors.astype(np.float32),
                np.array(ids, dtype=np.int64),
            )
        return ids

    # ------------------------------------------------------------------ #
    # Read path
    # ------------------------------------------------------------------ #
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return up to k most similar items as dicts with score + metadata.

        If user_id is given, results are post-filtered to that user. For
        production scale we'd push the filter into FAISS via IDSelector, but
        post-filtering with over-fetch is fine at this size.
        """
        if self.index.ntotal == 0:
            return []

        # Over-fetch when filtering, so we still have k results after the filter.
        fetch_k = k * 5 if user_id else k
        fetch_k = min(fetch_k, self.index.ntotal)

        q = query_vector.reshape(1, -1).astype(np.float32)
        scores, ids = self.index.search(q, fetch_k)

        results: List[Dict[str, Any]] = []
        for score, item_id in zip(scores[0], ids[0]):
            if item_id == -1:  # FAISS uses -1 for empty slots
                continue
            row = self.conn.execute(
                "SELECT text, metadata, user_id, created_at "
                "FROM items WHERE id = ?",
                (int(item_id),),
            ).fetchone()
            if row is None:
                continue
            text, metadata_json, row_user_id, created_at = row
            if user_id and row_user_id != user_id:
                continue
            results.append(
                {
                    "id": int(item_id),
                    "text": text,
                    "score": float(score),
                    "metadata": json.loads(metadata_json) if metadata_json else {},
                    "user_id": row_user_id,
                    "created_at": created_at,
                }
            )
            if len(results) >= k:
                break
        return results

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return int(self.index.ntotal)

    def save(self) -> None:
        """Persist FAISS to disk. SQLite is already on disk via commits."""
        with self._lock:
            faiss.write_index(self.index, self.index_path)
            logger.info("Saved FAISS index (%d vectors) to %s",
                        self.index.ntotal, self.index_path)

    def close(self) -> None:
        self.save()
        self.conn.close()
