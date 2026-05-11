"""
End-to-end demo of Recall.

Simulates a "lead intelligence" use case: we ingest a corpus of company
descriptions tagged by user (sales-rep), then run semantic queries against
it and show retrieval quality.
"""
import logging
import time

from service import RetrievalService

logging.basicConfig(level=logging.WARNING)  # quiet model load logs for the demo


def banner(s: str) -> None:
    print(f"\n{'=' * 72}\n  {s}\n{'=' * 72}")


def main() -> None:
    banner("1. Initializing service (loads embedding model + opens stores)")
    t0 = time.time()
    svc = RetrievalService(data_dir="./demo_data")
    print(f"   ready in {time.time() - t0:.2f}s | dim={svc.embedder.dim}")

    # --- corpus -------------------------------------------------------- #
    corpus = [
        ("Acme Cloud — SaaS platform for distributed log analytics.",      "rep_alice", {"industry": "devtools"}),
        ("Northwind Health — telemedicine app for rural clinics.",         "rep_alice", {"industry": "healthtech"}),
        ("Globex Robotics — warehouse automation and fulfillment robots.", "rep_bob",   {"industry": "robotics"}),
        ("Initech Payroll — small-business payroll & HR software.",        "rep_bob",   {"industry": "fintech"}),
        ("Hooli AI — large-language-model fine-tuning platform.",          "rep_alice", {"industry": "ai"}),
        ("Pied Piper — peer-to-peer video compression CDN.",               "rep_bob",   {"industry": "infrastructure"}),
        ("Wonka Foods — direct-to-consumer organic snack brand.",          "rep_alice", {"industry": "cpg"}),
        ("Stark Industries — defense-grade battery manufacturing.",        "rep_bob",   {"industry": "hardware"}),
        ("Wayne Biotech — CRISPR gene-editing therapeutics.",              "rep_alice", {"industry": "biotech"}),
        ("Cyberdyne MLOps — model monitoring and drift detection SaaS.",   "rep_bob",   {"industry": "ai"}),
    ]

    banner("2. Batched ingestion")
    t0 = time.time()
    ids = svc.ingest_batch(
        texts=[c[0] for c in corpus],
        user_ids=[c[1] for c in corpus],
        metadatas=[c[2] for c in corpus],
    )
    dt = time.time() - t0
    print(f"   inserted {len(ids)} items in {dt * 1000:.1f}ms "
          f"({dt * 1000 / len(ids):.1f}ms/item end-to-end)")
    print(f"   stats: {svc.stats()}")

    # --- queries ------------------------------------------------------- #
    queries = [
        "companies working on machine learning infrastructure",
        "healthcare technology for underserved populations",
        "physical robots and hardware manufacturing",
        "tools for software engineers",
    ]

    banner("3. Semantic search (global, top-3)")
    for q in queries:
        t0 = time.time()
        hits = svc.search(q, k=3)
        dt_ms = (time.time() - t0) * 1000
        print(f"\n  Q: {q!r}   [{dt_ms:.1f}ms]")
        for h in hits:
            print(f"     {h['score']:.3f}  {h['text']}")

    banner("4. Per-user search (rep_alice only)")
    q = "AI and machine learning companies"
    hits = svc.search(q, k=5, user_id="rep_alice")
    print(f"\n  Q: {q!r}  (filtered to rep_alice)")
    for h in hits:
        print(f"     {h['score']:.3f}  [{h['user_id']}] {h['text']}")

    banner("5. Persist FAISS index to disk")
    svc.persist()
    print("   done — vectors saved, will reload on next start")


if __name__ == "__main__":
    main()
