from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever

LEGAL_SYNONYMS = {
    "doanh nghiệp nhỏ": "DNNVV",
    "DNNVV": "doanh nghiệp nhỏ và vừa",
    "hợp đồng lao động": "HĐLĐ",
    "công ty": "doanh nghiệp",
    "thuê người làm": "giao kết hợp đồng lao động",
    "sa thải": "chấm dứt hợp đồng lao động",
    "phá sản": "giải thể doanh nghiệp",
    "vốn điều lệ": "vốn góp",
    "cổ đông": "thành viên góp vốn",
    "tiền lương": "tiền công",
}


class HybridRetriever:
    def __init__(self):
        print("Loading BM25...")
        self.bm25 = BM25Retriever()
        print("Loading Dense...")
        self.dense = DenseRetriever()

    def _rrf(self, results_list, k=60):
        scores = {}
        for results in results_list:
            for rank, r in enumerate(results):
                doc_id = r["doc"]["id"]
                scores.setdefault(doc_id, {"doc": r["doc"], "rrf": 0.0})
                scores[doc_id]["rrf"] += 1 / (k + rank + 1)
        return sorted(scores.values(), key=lambda x: x["rrf"], reverse=True)

    def _expand(self, question):
        expanded = []
        for k, v in LEGAL_SYNONYMS.items():
            if k in question:
                expanded.append(question.replace(k, v))
        return expanded

    def search(self, query, top_k=20, expand=True):
        queries = [query]
        if expand:
            queries.extend(self._expand(query))

        all_results = []
        for q in queries:
            all_results.append(self.bm25.search(q, top_k=50))
            all_results.append(self.dense.search(q, top_k=50))

        return self._rrf(all_results)[:top_k]
