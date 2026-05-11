"""
Unit tests for Recall.

Run with:  python -m pytest tests.py -v
or simply: python tests.py
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

from embedder import Embedder, _HashingEmbedder
from service import RetrievalService
from vector_store import VectorStore


class TestHashingEmbedder(unittest.TestCase):
    def test_dim_and_norm(self):
        emb = _HashingEmbedder(dim=128)
        v = emb._embed_one("hello world")
        self.assertEqual(v.shape, (128,))
        # L2-normalized
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_determinism(self):
        emb = _HashingEmbedder(dim=64)
        a = emb._embed_one("the quick brown fox")
        b = emb._embed_one("the quick brown fox")
        np.testing.assert_array_equal(a, b)

    def test_empty_text(self):
        emb = _HashingEmbedder(dim=32)
        v = emb._embed_one("")
        # all zeros — degenerate but well-defined
        self.assertEqual(v.shape, (32,))
        self.assertAlmostEqual(float(np.linalg.norm(v)), 0.0)


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = VectorStore(dim=8, data_dir=self.tmp)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _vec(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(8).astype(np.float32)
        return v / np.linalg.norm(v)

    def test_add_and_search(self):
        v1 = self._vec(1)
        v2 = self._vec(2)
        id1 = self.store.add("alpha", v1, user_id="u1")
        id2 = self.store.add("beta", v2, user_id="u2")
        self.assertNotEqual(id1, id2)
        self.assertEqual(self.store.count(), 2)

        # query exactly v1 — must come back first with score ~ 1.0
        hits = self.store.search(v1, k=2)
        self.assertEqual(hits[0]["id"], id1)
        self.assertAlmostEqual(hits[0]["score"], 1.0, places=4)

    def test_user_filter(self):
        for i in range(5):
            self.store.add(f"u1-item-{i}", self._vec(100 + i), user_id="u1")
        for i in range(5):
            self.store.add(f"u2-item-{i}", self._vec(200 + i), user_id="u2")
        hits = self.store.search(self._vec(100), k=5, user_id="u1")
        self.assertTrue(all(h["user_id"] == "u1" for h in hits))

    def test_dim_validation(self):
        with self.assertRaises(ValueError):
            self.store.add("x", np.zeros(7, dtype=np.float32))

    def test_persist_and_reload(self):
        id1 = self.store.add("persisted", self._vec(42))
        self.store.save()
        # Re-open from disk
        store2 = VectorStore(dim=8, data_dir=self.tmp)
        try:
            self.assertEqual(store2.count(), 1)
            hits = store2.search(self._vec(42), k=1)
            self.assertEqual(hits[0]["id"], id1)
            self.assertEqual(hits[0]["text"], "persisted")
        finally:
            store2.close()


class TestRetrievalService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.svc = RetrievalService(data_dir=self.tmp)

    def tearDown(self):
        self.svc.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ingest_rejects_empty(self):
        with self.assertRaises(ValueError):
            self.svc.ingest("   ")

    def test_search_rejects_empty(self):
        with self.assertRaises(ValueError):
            self.svc.search("")

    def test_end_to_end(self):
        self.svc.ingest("apples and oranges", user_id="u1")
        self.svc.ingest("rockets to mars",     user_id="u1")
        self.svc.ingest("payroll software",    user_id="u2")
        hits = self.svc.search("oranges", k=2)
        self.assertGreater(len(hits), 0)
        # The lexical match should rank first under hashing embedder
        self.assertEqual(hits[0]["text"], "apples and oranges")

    def test_batch_ingest(self):
        ids = self.svc.ingest_batch(
            ["one", "two", "three"],
            user_ids=["u1", "u1", "u2"],
        )
        self.assertEqual(len(ids), 3)
        self.assertEqual(self.svc.stats()["total_items"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
