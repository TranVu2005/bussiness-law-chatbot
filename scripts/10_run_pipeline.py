"""
Chạy pipeline trên toàn bộ dataset và lưu kết quả.

Cách dùng:
  python scripts/10_run_pipeline.py                    # chạy tất cả 2000 câu
  python scripts/10_run_pipeline.py --limit 50         # chỉ chạy 50 câu (test)
  python scripts/10_run_pipeline.py --limit 50 --bench # benchmark + ước tính thời gian
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.pipeline import LegalQAPipeline

INPUT  = "datasets/R2AIStage1DATA.json"
OUTPUT = "outputs/results.json"


def benchmark(pipeline, questions, n=5):
    print(f"\n--- Benchmark {n} câu (đầy đủ 4 tầng) ---")
    times = {"retrieval": [], "rerank": [], "selector": [], "generate": [], "total": []}

    for q in questions[:n]:
        t0 = time.perf_counter()
        candidates = pipeline.retriever.search(q["question"], top_k=100)
        t1 = time.perf_counter()
        reranked = pipeline.reranker.rerank(q["question"], candidates, top_k=20)
        t2 = time.perf_counter()
        selected = pipeline.selector.select(q["question"], reranked)
        t3 = time.perf_counter()
        pipeline.generator.generate(q["question"], selected)
        t4 = time.perf_counter()

        times["retrieval"].append(t1 - t0)
        times["rerank"].append(t2 - t1)
        times["selector"].append(t3 - t2)
        times["generate"].append(t4 - t3)
        times["total"].append(t4 - t0)

    avg = {k: sum(v) / len(v) for k, v in times.items()}
    print(f"  [1] Retrieval : {avg['retrieval']:.2f}s")
    print(f"  [2] Reranker  : {avg['rerank']:.2f}s")
    print(f"  [3] Selector  : {avg['selector']:.2f}s  (LLM)")
    print(f"  [4] Generator : {avg['generate']:.2f}s  (LLM)")
    print(f"  Total/câu     : {avg['total']:.2f}s")
    total_2k = avg["total"] * 2000
    h, rem = divmod(int(total_2k), 3600)
    m = rem // 60
    print(f"\n  Ước tính 2000 câu: ~{h}h {m:02d}m")
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    questions = json.load(open(INPUT, encoding="utf-8"))
    if args.limit:
        questions = questions[:args.limit]

    print(f"Câu hỏi: {len(questions)}")
    pipeline = LegalQAPipeline()

    if args.bench:
        benchmark(pipeline, questions, n=min(5, len(questions)))
        if not args.limit:
            return

    os.makedirs("outputs", exist_ok=True)
    t_start = time.perf_counter()
    pipeline.run_batch(INPUT, OUTPUT, limit=args.limit)
    elapsed = time.perf_counter() - t_start

    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    n = len(questions)
    print(f"\nTổng thời gian: {h}h {m:02d}m {s:02d}s ({elapsed/n:.1f}s/câu)")


if __name__ == "__main__":
    main()
