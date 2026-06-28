import torch
from sentence_transformers import CrossEncoder

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Reranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3"):
        self.model = CrossEncoder(model_name, device=_DEVICE)
        print(f"  Reranker device: {_DEVICE}")

    def rerank(self, query, candidates, top_k=10):
        if not candidates:
            return []
        pairs = [(query, c["doc"]["content"][:1000]) for c in candidates]
        scores = self.model.predict(pairs)
        scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        results = []
        for doc, score in scored[:top_k]:
            doc["rerank_score"] = float(score)
            results.append(doc)
        return results
