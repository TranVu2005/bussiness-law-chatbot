"""
Cấu hình tập trung cho lớp serving (production demo).

Gom mọi hằng số trước đây hard-code rải rác trong pipeline/retriever/generator
về một chỗ, đọc từ biến môi trường để phục vụ Docker. Dùng pydantic-settings;
nếu chưa cài (môi trường competition cũ) thì fallback sang đọc os.environ thuần
để không phá luồng batch hiện có.
"""
from __future__ import annotations

import os

try:
    from pydantic_settings import BaseSettings
    from pydantic import Field

    class Settings(BaseSettings):
        # --- Paths (giữ nguyên layout dự án) ---
        corpus_path: str = "corpus/corpus/corpus_final.jsonl"
        faiss_index_path: str = "data/faiss.index"
        bm25_pickle_path: str = "data/bm25.pkl"
        bm25_vocab_path: str = "data/bm25_vocab.json"
        embedding_config_path: str = "data/embedding_config.json"

        # --- Retriever backend: "qdrant" (production) | "faiss" (fallback/local) ---
        retriever: str = Field("qdrant", validation_alias="RETRIEVER")

        # --- Qdrant ---
        qdrant_url: str = Field("http://localhost:6333", validation_alias="QDRANT_URL")
        qdrant_collection: str = Field("legal_articles", validation_alias="QDRANT_COLLECTION")
        qdrant_api_key: str | None = Field(None, validation_alias="QDRANT_API_KEY")

        # --- Models ---
        reranker_model: str = Field("BAAI/bge-reranker-v2-m3", validation_alias="RERANKER_MODEL")
        selector_model: str = Field("qwen2.5:7b", validation_alias="SELECTOR_MODEL")
        generator_model: str = Field("qwen2.5:7b", validation_alias="GENERATOR_MODEL")
        # Ollama đọc OLLAMA_HOST từ env một cách tự nhiên; expose ở đây để health-check.
        ollama_host: str = Field("http://localhost:11434", validation_alias="OLLAMA_HOST")

        # --- Retrieval / rerank / selector knobs (mặc định = giá trị pipeline đang dùng) ---
        retrieval_top_k: int = Field(100, validation_alias="RETRIEVAL_TOP_K")
        rerank_top_k: int = Field(20, validation_alias="RERANK_TOP_K")
        selector_floor: int = Field(3, validation_alias="SELECTOR_FLOOR")
        selector_cap: int = Field(8, validation_alias="SELECTOR_CAP")

        # --- Guardrails ---
        offtopic_threshold: float = Field(0.05, validation_alias="OFFTOPIC_THRESHOLD")
        guardrails_enabled: bool = Field(True, validation_alias="GUARDRAILS_ENABLED")

        # --- API ---
        rate_limit: str = Field("20/minute", validation_alias="RATE_LIMIT")
        cors_origins: str = Field("*", validation_alias="CORS_ORIGINS")

        class Config:
            env_file = ".env"
            extra = "ignore"

    settings = Settings()

except ImportError:  # pragma: no cover - fallback khi chưa cài pydantic-settings
    class _Fallback:
        def __init__(self):
            g = os.environ.get
            self.corpus_path = "corpus/corpus/corpus_final.jsonl"
            self.faiss_index_path = "data/faiss.index"
            self.bm25_pickle_path = "data/bm25.pkl"
            self.bm25_vocab_path = "data/bm25_vocab.json"
            self.embedding_config_path = "data/embedding_config.json"
            self.retriever = g("RETRIEVER", "qdrant")
            self.qdrant_url = g("QDRANT_URL", "http://localhost:6333")
            self.qdrant_collection = g("QDRANT_COLLECTION", "legal_articles")
            self.qdrant_api_key = g("QDRANT_API_KEY")
            self.reranker_model = g("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
            self.selector_model = g("SELECTOR_MODEL", "qwen2.5:7b")
            self.generator_model = g("GENERATOR_MODEL", "qwen2.5:7b")
            self.ollama_host = g("OLLAMA_HOST", "http://localhost:11434")
            self.retrieval_top_k = int(g("RETRIEVAL_TOP_K", "100"))
            self.rerank_top_k = int(g("RERANK_TOP_K", "20"))
            self.selector_floor = int(g("SELECTOR_FLOOR", "3"))
            self.selector_cap = int(g("SELECTOR_CAP", "8"))
            self.offtopic_threshold = float(g("OFFTOPIC_THRESHOLD", "0.05"))
            self.guardrails_enabled = g("GUARDRAILS_ENABLED", "true").lower() == "true"
            self.rate_limit = g("RATE_LIMIT", "20/minute")
            self.cors_origins = g("CORS_ORIGINS", "*")

    settings = _Fallback()
