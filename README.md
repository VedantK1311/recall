# Recall

**Semantic search in a box.** Recall accepts text, embeds it, stores the
vectors, and retrieves the most relevant matches in real time. It's the
core capability behind personalization, lead intelligence, and
recommendation features.

## Architecture

```
                    ┌────────────────────────────────────┐
   HTTP request ──▶ │            FastAPI (api.py)        │
                    │  /ingest  /ingest/batch  /search   │
                    └─────────────────┬──────────────────┘
                                      │
                                      ▼
                    ┌────────────────────────────────────┐
                    │   RetrievalService (service.py)    │
                    │   validation • orchestration       │
                    └───────┬───────────────────┬────────┘
                            │                   │
                            ▼                   ▼
                  ┌──────────────────┐  ┌──────────────────┐
                  │ Embedder         │  │ VectorStore      │
                  │ (embedder.py)    │  │ (vector_store.py)│
                  │                  │  │                  │
                  │ MiniLM-L6-v2     │  │ FAISS IndexFlatIP│
                  │ 384-dim vectors  │  │ + SQLite metadata│
                  │ hashing fallback │  │ persisted to disk│
                  └──────────────────┘  └──────────────────┘
```

### Why these choices

| Concern              | Choice                          | Why                                                                                                              |
| -------------------- | ------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Embedding model      | `all-MiniLM-L6-v2` (384-dim)    | Strong quality-to-size ratio. ~80MB, CPU-fast, well-benchmarked. Easy to swap via the Embedder interface.        |
| Vector index         | FAISS `IndexFlatIP` w/ `IDMap2` | Exact cosine sim on normalized vectors. Sub-ms search up to ~1M vectors. Path to ANN (IVF/HNSW) is one line.     |
| Metadata             | SQLite                          | Same id space as FAISS. Single-file, zero ops, fine up to millions of rows. Trivial to lift to Postgres later.   |
| API                  | FastAPI + Pydantic              | Async, typed, OpenAPI for free, the industry default for ML serving.                                             |
| Model loaded once    | `lifespan` context              | The embedding model load dominates cold start — must not happen per-request.                                     |
| Concurrency safety   | `threading.Lock` on writes      | FAISS `add()` is not thread-safe; reads are. Lock guards `add + sqlite-insert` atomicity, not the read path.     |
| Offline / CI         | Hashing fallback embedder       | If HuggingFace is unreachable, falls back to signed-hashing features. Pipeline stays functional for tests / air-gapped deploys. |

## Files

| File              | Role                                                            |
| ----------------- | --------------------------------------------------------------- |
| `embedder.py`     | Text → 384-dim float32 vectors. MiniLM with hashing fallback.   |
| `vector_store.py` | FAISS index + SQLite metadata, with persistence and locking.    |
| `service.py`      | Validation and orchestration layer. The reusable Python API.    |
| `api.py`          | FastAPI HTTP surface.                                           |
| `demo.py`         | End-to-end demo script: ingest a corpus, run several queries.   |
| `tests.py`        | 11 unit tests covering the embedder, store, and service.        |
| `requirements.txt`| Pinned-minimum dependencies.                                    |

## Quick start

```bash
pip install -r requirements.txt
python demo.py                              # canned end-to-end demo
python tests.py                             # run unit tests
uvicorn api:app --host 0.0.0.0 --port 8000  # start the HTTP server
```

## API

### `POST /ingest`

```json
{ "text": "Tesla — EVs and solar", "user_id": "u1", "metadata": {"sector": "energy"} }
```

→ `{"id": 1, "text": "...", "user_id": "u1"}`

### `POST /ingest/batch`

```json
{
  "texts":    ["item one", "item two"],
  "user_ids": ["u1", "u2"],
  "metadatas":[{"tag":"a"}, {"tag":"b"}]
}
```

→ `{"ids": [2, 3], "count": 2}`

### `POST /search`

```json
{ "query": "rockets and space", "k": 3, "user_id": "u1" }
```

→ ranked list of hits with `id`, `text`, `score`, `metadata`, `user_id`, `created_at`.
`user_id` is optional — omit it to search globally.

### `GET /stats`, `GET /health`, `POST /persist`

Index size, liveness, and manual flush of the FAISS index to disk.

Interactive docs at `http://localhost:8000/docs`.

## Production hardening — what I'd add next

These are deliberate cuts to keep the system small. Each is the natural next move depending on scale and constraints:

- **Scale past ~1M vectors.** Swap `IndexFlatIP` for `IndexHNSWFlat` or `IndexIVFPQ` — same VectorStore API, drops recall to ~95–99% but flat → log-time search.
- **Push filter into the index.** Replace post-filter over-fetch with FAISS `IDSelector` so per-user search stays fast at large scale.
- **Move metadata to Postgres** with the same int id as a primary key. SQLite is fine until concurrent writers show up.
- **Auth + rate limits.** API keys, per-user QPS caps, request IDs in logs.
- **Observability.** Prometheus counters for ingest/search QPS, latency histograms, recall sampling.
- **Re-ranking.** For top-of-funnel quality, retrieve k=50 with the bi-encoder, re-rank top-10 with a cross-encoder (e.g. `ms-marco-MiniLM-L-6-v2`).
- **Model versioning.** Embed model name + version into the SQLite row so re-indexing is trackable when the embedder changes.
- **Containerize.** Multi-stage Dockerfile, model baked into the image so cold start is fast and deterministic.
- **Background persistence.** Currently saves on shutdown / on demand. Add a periodic snapshot task.
