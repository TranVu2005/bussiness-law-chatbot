import pickle
import json
from underthesea import word_tokenize


class BM25Retriever:
    def __init__(self, corpus_path="corpus/corpus/corpus_final.jsonl",
                 index_path="data/bm25.pkl"):
        self.corpus = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
        with open(index_path, "rb") as f:
            self.bm25 = pickle.load(f)

    def _tok(self, text):
        return word_tokenize(text, format="text").split()

    def search(self, query, top_k=50):
        scores = self.bm25.get_scores(self._tok(query))
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [{"doc": self.corpus[i], "score": float(scores[i])}
                for i in idx if scores[i] > 0]
