"""
Sinh bộ eval MULTI-ARTICLE để đo recall trên câu cần nhiều điều (giống câu
multi-hop/cross-doc của cuộc thi). synthetic_qa.json chỉ có 1 điều/câu nên
không đo được khả năng gom nhiều điều — file này bù khuyết điểm đó.

Chiến lược (không cần LLM): với mỗi văn bản, gom các Điều liền kề có tiêu đề
rõ ràng thành 1 "câu hỏi tổng hợp", ground-truth = tập các dieu_id đó.

Chạy: python scripts/make_crossdoc_eval.py
Kết quả: corpus/corpus/crossdoc_eval.json
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import json
import random
from collections import defaultdict
from pathlib import Path

CORPUS = "corpus/corpus/corpus_final.jsonl"
OUT = "corpus/corpus/crossdoc_eval.json"
N_TARGET = 80
GROUP_SIZE = 3   # số điều mỗi câu (multi-hop)


def main():
    random.seed(42)
    # Gom điều theo văn bản (chỉ chunk_type=dieu, có tiêu đề)
    by_doc = defaultdict(list)
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c.get("chunk_type") != "dieu":
                continue
            title = (c.get("article_title") or "").strip()
            if len(title) < 8:   # bỏ điều không có tiêu đề ý nghĩa
                continue
            by_doc[c["doc_code"]].append(c)

    # Văn bản có đủ điều để ghép
    docs = [d for d, arts in by_doc.items() if len(arts) >= GROUP_SIZE]
    random.shuffle(docs)

    eval_set = []
    for doc_code in docs:
        if len(eval_set) >= N_TARGET:
            break
        arts = by_doc[doc_code]
        # Sắp theo article_number để lấy các điều liền kề (cùng chủ đề chương)
        try:
            arts = sorted(arts, key=lambda c: int(c.get("article_number", "0") or 0))
        except ValueError:
            pass
        # Lấy 1 cụm liền kề ngẫu nhiên
        start = random.randint(0, len(arts) - GROUP_SIZE)
        group = arts[start:start + GROUP_SIZE]

        titles = [g["article_title"].strip().rstrip(".") for g in group]
        doc_name = group[0]["doc_name"]
        question = (
            f"Theo {doc_name}, quy định về "
            + ", ".join(titles[:-1]) + f" và {titles[-1]} như thế nào?"
        )
        gold_ids = [g.get("dieu_id", g["id"]) for g in group]
        eval_set.append({
            "question": question,
            "gold_ids": gold_ids,
            "doc_code": doc_code,
            "n_gold": len(gold_ids),
        })

    Path(OUT).write_text(json.dumps(eval_set, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tạo {len(eval_set)} câu multi-article ({GROUP_SIZE} điều/câu) → {OUT}")
    print("\nVí dụ:")
    for e in eval_set[:3]:
        print(f"  Q: {e['question'][:90]}")
        print(f"  Gold ({e['n_gold']}): {e['gold_ids']}")
        print()


if __name__ == "__main__":
    main()
