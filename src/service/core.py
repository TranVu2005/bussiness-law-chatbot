"""
Service core — singleton pipeline cho serving (load model 1 lần, dùng nhiều request).

Tái dùng nguyên các tầng của pipeline thi đấu:
  Retriever (Qdrant production | FAISS fallback) -> Reranker -> LLMSelector -> Generator
và bọc thêm Input/Output Guardrails. Cung cấp 2 chế độ:
  - answer()  : trả full (đồng bộ)
  - stream()  : yield event cho UI streaming (SSE)

pipeline.py (batch competition) giữ nguyên, không bị ảnh hưởng.
"""
import torch

from ..reranker.reranker import Reranker
from ..reranker.llm_reranker import LLMSelector
from ..generator.llm_generator import LegalAnswerGenerator
from .config import settings
from .guardrails import InputGuard, OutputGuard

_core = None


def get_core():
    global _core
    if _core is None:
        _core = ServiceCore()
    return _core


class ServiceCore:
    def __init__(self):
        print(f"Initializing service core (retriever={settings.retriever})...")
        self.retriever = self._build_retriever()
        self.reranker = Reranker(settings.reranker_model)
        self.selector = LLMSelector(
            model=settings.selector_model,
            floor=settings.selector_floor,
            cap=settings.selector_cap,
        )
        self.generator = LegalAnswerGenerator(model=settings.generator_model)
        self.input_guard = InputGuard(embed_fn=self._embed_fn())
        self.output_guard = OutputGuard()
        print("Service core ready.")

    def _build_retriever(self):
        if settings.retriever == "qdrant":
            from ..retrieval.qdrant_retriever import QdrantRetriever
            return QdrantRetriever()
        from ..retrieval.hybrid_search import HybridRetriever
        return HybridRetriever()

    def _embed_fn(self):
        """Hàm encode query (đã normalize) để Input Guard tái dùng, không load model thứ 2."""
        r = self.retriever
        if hasattr(r, "_dense"):                 # QdrantRetriever
            return r._dense
        dense = getattr(r, "dense", None)        # HybridRetriever -> DenseRetriever
        if dense is not None:
            def fn(text):
                q = ("query: " + text) if dense.is_e5 else text
                return dense.model.encode([q], normalize_embeddings=True)[0]
            return fn
        return None

    # --- shared retrieval + selection ---
    def _select(self, question):
        candidates = self.retriever.search(question, top_k=settings.retrieval_top_k)
        if not candidates:
            return [], [], []
        reranked = self.reranker.rerank(question, candidates, top_k=settings.rerank_top_k)
        selected = self.selector.select(question, reranked)
        relevant_articles = list(dict.fromkeys(
            a["doc"].get("dieu_id", a["doc"]["id"]) for a in selected
        ))
        relevant_docs = list(dict.fromkeys(
            f"{a['doc']['doc_code']}|{a['doc']['doc_name']}" for a in selected
        ))
        return selected, relevant_articles, relevant_docs

    @staticmethod
    def _free_vram():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- mode 1: full ---
    def answer(self, question, qid=None):
        guard = self.input_guard.check(question)
        if not guard.allowed:
            return {"id": qid, "question": question, "answer": guard.message,
                    "relevant_docs": [], "relevant_articles": [],
                    "blocked": guard.category, "warnings": []}

        selected, ra, rd = self._select(question)
        self._free_vram()
        raw = self.generator.generate(question, selected)
        clean, warnings = self.output_guard.check(raw, selected)
        grounded = bool(selected)
        return {"id": qid, "question": question, "answer": clean,
                "relevant_docs": rd if grounded else [],
                "relevant_articles": ra if grounded else [],
                "blocked": None, "warnings": warnings}

    # --- mode 2: streaming (yield dict event) ---
    def stream(self, question, qid=None):
        guard = self.input_guard.check(question)
        if not guard.allowed:
            yield {"type": "blocked", "category": guard.category, "message": guard.message}
            return

        selected, ra, rd = self._select(question)
        yield {"type": "meta", "relevant_articles": ra, "relevant_docs": rd}

        if not selected:
            from .guardrails.output_guard import FALLBACK_ANSWER
            yield {"type": "token", "text": FALLBACK_ANSWER}
            yield {"type": "done", "answer": FALLBACK_ANSWER, "warnings": ["grounding: fallback"]}
            return

        self._free_vram()
        buffer = ""
        for piece in self.generator.generate_stream(question, selected):
            buffer += piece
            yield {"type": "token", "text": piece}

        clean, warnings = self.output_guard.check(buffer, selected)
        yield {"type": "done", "answer": clean, "warnings": warnings}
