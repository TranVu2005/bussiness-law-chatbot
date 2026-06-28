"""
Tạo ~1500-2000 cặp câu hỏi-điều luật bằng Qwen2.5-3B để test retriever.
Kết quả lưu vào corpus/corpus/synthetic_qa.json
"""
import json
import random

import ollama
from tqdm import tqdm

CORPUS_PATH = "corpus/corpus/corpus_final.jsonl"
OUTPUT_PATH = "corpus/corpus/synthetic_qa.json"
SAMPLE_SIZE = 700
QUESTIONS_PER_ARTICLE = 3


def gen_questions(article, n=QUESTIONS_PER_ARTICLE):
    prompt = f"""Bạn là chuyên gia pháp lý. Tạo {n} câu hỏi khác nhau mà chủ doanh nghiệp SME
có thể hỏi, mà câu trả lời nằm trong điều luật sau. Dùng ngôn ngữ tự nhiên, không kỹ thuật.

ĐIỀU LUẬT:
{article['content'][:600]}

Trả về {n} câu hỏi, mỗi câu 1 dòng, không đánh số, kết thúc bằng dấu hỏi:"""

    try:
        resp = ollama.generate(
            model="qwen2.5:3b",
            prompt=prompt,
            options={"temperature": 0.7, "num_predict": 250},
        )
        return [
            q.strip()
            for q in resp["response"].split("\n")
            if q.strip().endswith("?") and len(q.strip()) > 15
        ][:n]
    except Exception as e:
        print(f"  Error generating for {article.get('id', '?')}: {e}")
        return []


def main():
    corpus = [json.loads(l) for l in open(CORPUS_PATH, encoding="utf-8")]
    sample = random.sample(corpus, min(SAMPLE_SIZE, len(corpus)))

    pairs = []
    for art in tqdm(sample, desc="Generating Q&A"):
        for q in gen_questions(art):
            pairs.append({
                "question": q,
                "gold_id": art["id"],
                "doc_code": art["doc_code"],
                "article": art["article"],
            })

    json.dump(pairs, open(OUTPUT_PATH, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"Done: {len(pairs)} synthetic Q&A → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
