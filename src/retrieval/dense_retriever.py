import json
import torch
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DenseRetriever:
    def __init__(self, corpus_path="corpus/corpus/corpus_final.jsonl",
                 index_path="data/faiss.index",
                 config_path="data/embedding_config.json"):
        self.corpus = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
        self.index = faiss.read_index(index_path)
        cfg = json.load(open(config_path, encoding="utf-8"))
        self.model = SentenceTransformer(cfg["model_name"], device=_DEVICE)
        self.is_e5 = cfg["is_e5"]
        print(f"  Dense device: {_DEVICE}")

    def search(self, query, top_k=50):
        q = ("query: " + query) if self.is_e5 else query
        emb = self.model.encode([q], normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(emb, top_k)
        return [{"doc": self.corpus[i], "score": float(scores[0][j])}
                for j, i in enumerate(idx[0]) if i >= 0]
