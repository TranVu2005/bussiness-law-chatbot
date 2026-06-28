"""
Đánh giá retrieval cho metric F2 của cuộc thi (Recall ×2 Precision).

Hai phần:
  A. Recall@k thuần (ceiling của hybrid retriever) — không rerank.
  B. Mô phỏng chiến lược output: cross-encoder rerank → dedup article-level
     → lấy top-N → tính Precision/Recall/F2 ở nhiều N để tune floor/cap.

Dataset:
  --data synthetic   (mặc định) corpus/corpus/synthetic_qa.json  (1 gold/câu)
  --data crossdoc    corpus/corpus/crossdoc_eval.json            (nhiều gold/câu)

Chạy:
  python scripts/evaluate_retriever.py --n 200
  python scripts/evaluate_retriever.py --data crossdoc
"""
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import argparse
import json
import random
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

K_VALUES = [1, 5, 10, 20, 50, 100]
N_VALUES = [3, 5, 8, 10]   # số điều trả về (mô phỏng cap)


def load_eval(data):
    if data == "crossdoc":
        items = json.load(open("corpus/corpus/crossdoc_eval.json", encoding="utf-8"))
        return [(it["question"], set(it["gold_ids"])) for it in items]
    items = json.load(open("corpus/corpus/synthetic_qa.json", encoding="utf-8"))
    return [(it["question"], {it["gold_id"].strip()}) for it in items]


def f2(precision, recall):
    if precision == 0 and recall == 0:
        return 0.0
    return (5 * precision * recall) / (4 * precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--data", choices=["synthetic", "crossdoc"], default="synthetic")
    ap.add_argument("--retriever", choices=["faiss", "qdrant"], default="faiss",
                    help="faiss = HybridRetriever cũ (parity baseline) | qdrant = QdrantRetriever")
    args = ap.parse_args()

    pairs = load_eval(args.data)
    if args.n:
        random.seed(42)
        pairs = random.sample(pairs, min(args.n, len(pairs)))
    print(f"Eval: {len(pairs)} câu | dataset={args.data}")

    from src.reranker.reranker import Reranker
    from src.reranker.llm_reranker import LLMSelector
    if args.retriever == "qdrant":
        from src.retrieval.qdrant_retriever import QdrantRetriever
        retriever = QdrantRetriever()
    else:
        from src.retrieval.hybrid_search import HybridRetriever
        retriever = HybridRetriever()
    reranker = Reranker()

    recall_at = defaultdict(int)                     # phần A
    pr_sum = {n: [0.0, 0.0, 0.0] for n in N_VALUES}  # phần B: [P, R, F2] tổng

    for i, (q, gold) in enumerate(pairs):
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(pairs)}]", end="\r", flush=True)

        cands = retriever.search(q, top_k=max(K_VALUES))
        ids = [c["doc"].get("dieu_id", c["doc"]["id"]).strip() for c in cands]

        # A. Recall@k thuần
        for k in K_VALUES:
            if gold & set(ids[:k]):
                recall_at[k] += 1

        # B. rerank top-20 → dedup article-level → top-N
        reranked = reranker.rerank(q, cands[:100], top_k=20)
        deduped = LLMSelector.dedup_articles(reranked)
        ded_ids = [c["doc"].get("dieu_id", c["doc"]["id"]).strip() for c in deduped]
        for n in N_VALUES:
            topn = set(ded_ids[:n])
            hit = len(topn & gold)
            precision = hit / max(len(topn), 1)
            recall = hit / max(len(gold), 1)
            pr_sum[n][0] += precision
            pr_sum[n][1] += recall
            pr_sum[n][2] += f2(precision, recall)

    N = len(pairs)
    print(f"\n{'='*52}")
    print(f"  A. RECALL@k (hybrid retriever, ceiling)")
    print(f"{'='*52}")
    for k in K_VALUES:
        pct = recall_at[k] / N * 100
        print(f"  Recall@{k:<4d} {pct:5.1f}%  {'#'*int(pct/2)}")

    print(f"\n{'='*52}")
    print(f"  B. CHIẾN LƯỢC OUTPUT (rerank->top-N) — metric F2")
    print(f"{'='*52}")
    print(f"  {'N':>3} | {'Precision':>9} | {'Recall':>7} | {'F2':>6}")
    print(f"  {'-'*3}-+-{'-'*9}-+-{'-'*7}-+-{'-'*6}")
    best = max(N_VALUES, key=lambda n: pr_sum[n][2])
    for n in N_VALUES:
        p, r, f = (x / N for x in pr_sum[n])
        mark = "  <- best F2" if n == best else ""
        print(f"  {n:>3} | {p:>9.3f} | {r:>7.3f} | {f:>6.3f}{mark}")
    print(f"\n  -> Goi y cap~{best} cho F2 cao nhat tren dataset nay.")


if __name__ == "__main__":
    main()
