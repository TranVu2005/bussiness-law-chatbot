import json
import torch
from .retrieval.hybrid_search import HybridRetriever
from .reranker.reranker import Reranker
from .reranker.llm_reranker import LLMSelector
from .generator.llm_generator import LegalAnswerGenerator

FALLBACK_ANSWER = (
    "Không tìm thấy điều luật liên quan trong cơ sở dữ liệu. "
    "Vui lòng tham khảo trực tiếp văn bản pháp luật chính thức."
)


class LegalQAPipeline:
    def __init__(self):
        print("Initializing pipeline...")
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.selector = LLMSelector(floor=3, cap=8)
        self.generator = LegalAnswerGenerator()
        print("Ready!")

    def answer(self, qid, question):
        # Stage [1]: Hybrid retrieval (BM25 + Dense + RRF)
        candidates = self.retriever.search(question, top_k=100)

        if not candidates:
            return {
                "id": qid, "question": question, "answer": FALLBACK_ANSWER,
                "relevant_docs": [], "relevant_articles": [],
            }

        # Stage [2]: Cross-encoder rerank → top-20 (còn ở mức chunk)
        reranked = self.reranker.rerank(question, candidates, top_k=20)

        # Stage [3]: LLM selector → tập điều liên quan (article-level, tối ưu F2)
        selected = self.selector.select(question, reranked)

        # relevant_articles / relevant_docs lấy TỪ tầng selector (không phải generator)
        relevant_articles = list(dict.fromkeys(
            a["doc"].get("dieu_id", a["doc"]["id"]) for a in selected
        ))
        relevant_docs = list(dict.fromkeys(
            f"{a['doc']['doc_code']}|{a['doc']['doc_name']}" for a in selected
        ))

        # Giải phóng VRAM cho Ollama trước khi generate
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stage [4]: Generator viết answer, trích dẫn các điều đã chọn
        answer = self.generator.generate(question, selected)

        return {
            "id": qid,
            "question": question,
            "answer": answer,
            "relevant_docs": relevant_docs,
            "relevant_articles": relevant_articles,
        }

    def run_batch(self, input_path, output_path, limit=None):
        questions = json.load(open(input_path, encoding="utf-8"))
        if limit:
            questions = questions[:limit]

        results = []
        for i, q in enumerate(questions):
            print(f"[{i+1}/{len(questions)}] {q['question'][:60]}...")
            try:
                results.append(self.answer(q["id"], q["question"]))
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    "id": q["id"], "question": q["question"],
                    "answer": "", "relevant_docs": [], "relevant_articles": [],
                })

            if (i + 1) % 100 == 0:
                json.dump(results, open(output_path + ".ckpt", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=2)

        json.dump(results, open(output_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"Saved {len(results)} → {output_path}")
