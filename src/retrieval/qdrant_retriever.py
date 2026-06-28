"""
Tầng [1] phiên bản production — Hybrid retrieval trên Qdrant (HNSW).

Thay FAISS + BM25Okapi in-RAM bằng Qdrant: dense (vietlegal-e5) + sparse (BM25 đã
bake trọng số phía doc, xem scripts/11_migrate_to_qdrant.py). Fusion RRF chạy ngay
trong Qdrant Query API. Giữ nguyên query expansion synonym pháp lý + RRF gộp nhiều
biến thể query ở tầng app (mirror hành vi HybridRetriever cũ).

Interface `search(query, top_k)` trả về list[{"doc": payload, "score": float}],
khớp với Reranker / LLMSelector / Generator hiện có.
"""
import json

import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from underthesea import word_tokenize

from .hybrid_search import LEGAL_SYNONYMS
from ..service.config import settings

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class QdrantRetriever:
    def __init__(self):
        self.client = QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60
        )
        self.collection = settings.qdrant_collection

        cfg = json.load(open(settings.embedding_config_path, encoding="utf-8"))
        self.model = SentenceTransformer(cfg["model_name"], device=_DEVICE)
        self.is_e5 = cfg["is_e5"]

        with open(settings.bm25_vocab_path, encoding="utf-8") as f:
            self.vocab = json.load(f)
        print(f"  Qdrant retriever ready (device={_DEVICE}, vocab={len(self.vocab):,})")

    # --- query encoders ---
    def _dense(self, query):
        q = ("query: " + query) if self.is_e5 else query
        return self.model.encode([q], normalize_embeddings=True)[0].tolist()

    def _sparse(self, query):
        # Query weight = tần suất token (khớp BM25Okapi.get_scores: cộng theo mỗi
        # lần token xuất hiện) => dot(query, doc) == đúng điểm BM25.
        toks = word_tokenize(query, format="text").split()
        idx = {}
        for t in toks:
            vid = self.vocab.get(t)
            if vid is not None:
                idx[vid] = idx.get(vid, 0.0) + 1.0
        return models.SparseVector(indices=list(idx.keys()), values=list(idx.values()))

    def _expand(self, question):
        out = []
        for k, v in LEGAL_SYNONYMS.items():
            if k in question:
                out.append(question.replace(k, v))
        return out

    def _hybrid_once(self, query, limit):
        sparse = self._sparse(query)
        prefetch = [models.Prefetch(query=self._dense(query), using="dense", limit=limit)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse, using="bm25", limit=limit))
        res = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return res.points

    @staticmethod
    def _rrf(results_list, k=60):
        scores = {}
        for results in results_list:
            for rank, p in enumerate(results):
                doc_id = p.payload["id"]
                scores.setdefault(doc_id, {"doc": p.payload, "score": 0.0})
                scores[doc_id]["score"] += 1 / (k + rank + 1)
        return sorted(scores.values(), key=lambda x: x["score"], reverse=True)

    def search(self, query, top_k=20, expand=True):
        queries = [query] + (self._expand(query) if expand else [])
        results_list = [self._hybrid_once(q, limit=top_k) for q in queries]
        if len(results_list) == 1:
            pts = results_list[0]
            return [{"doc": p.payload, "score": float(p.score)} for p in pts][:top_k]
        return self._rrf(results_list)[:top_k]
