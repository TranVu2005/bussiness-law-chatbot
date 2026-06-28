"""
Build BM25 + FAISS index từ corpus_final.jsonl
Chạy 1 lần, offline (CPU), kết quả lưu vào data/
"""
import json
import os
import pickle
import sys

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from underthesea import word_tokenize
from tqdm import tqdm

CORPUS_PATH = "corpus/corpus/corpus_final.jsonl"
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)


def load_corpus():
    corpus = []
    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                corpus.append(json.loads(line))
    print(f"Loaded {len(corpus):,} articles")
    return corpus


def build_bm25(corpus):
    print("Building BM25 index...")
    tokenized = [
        word_tokenize(doc["text_for_embedding"], format="text").split()
        for doc in tqdm(corpus, desc="Tokenizing")
    ]
    bm25 = BM25Okapi(tokenized)
    with open(f"{OUT_DIR}/bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"  Saved {OUT_DIR}/bm25.pkl")


def build_dense(corpus, model_name="mainguyen9/vietlegal-e5"):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Building dense index with {model_name} on {device}...")
    model = SentenceTransformer(model_name, device=device)

    is_e5 = "e5" in model_name.lower()
    texts = [
        ("passage: " if is_e5 else "") + doc["text_for_embedding"]
        for doc in corpus
    ]

    batch_size = 32
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype("float32"))

    faiss.write_index(index, f"{OUT_DIR}/faiss.index")
    np.save(f"{OUT_DIR}/embeddings.npy", embeddings)

    with open(f"{OUT_DIR}/embedding_config.json", "w", encoding="utf-8") as f:
        json.dump({"model_name": model_name, "is_e5": is_e5,
                   "dim": int(embeddings.shape[1])}, f)

    print(f"  Saved {OUT_DIR}/faiss.index ({embeddings.shape})")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "mainguyen9/vietlegal-e5"
    corpus = load_corpus()
    build_bm25(corpus)
    build_dense(corpus, model_name=model_name)
    print("\nDone! Index sẵn sàng cho retrieval pipeline.")
    print(f"  data/bm25.pkl")
    print(f"  data/faiss.index")
    print(f"  data/embeddings.npy")
    print(f"  data/embedding_config.json")
