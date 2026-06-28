"""
Migrate vector store: FAISS (dense) + BM25Okapi (sparse) -> Qdrant (HNSW hybrid).

Nguồn dữ liệu (tái sử dụng artefact đã build, KHÔNG re-embed / re-index):
  - data/faiss.index  : IndexFlatIP, 248,215 vector dense 1024-d, đã chuẩn hoá.
                        (embeddings.npy ĐÃ CŨ/lệch số lượng -> lấy vector từ faiss.index.)
  - data/bm25.pkl     : BM25Okapi (k1, b, avgdl, idf, doc_freqs, doc_len) trên cùng corpus.
  - corpus_final.jsonl: payload từng điều (cùng thứ tự với faiss/bm25).

BM25 -> sparse vector: bake công thức Okapi vào trọng số phía DOC, query side = 1.0:
    w(t, doc) = idf[t] * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))
=> dot(query_sparse, doc_sparse) == điểm BM25, tận dụng tokenizer underthesea cũ.

Chạy:
    python scripts/11_migrate_to_qdrant.py            # full 248k
    python scripts/11_migrate_to_qdrant.py --limit 2000   # smoke: chỉ 2000 điểm đầu
"""
import argparse
import json
import os
import pickle
import sys

import faiss
import numpy as np
from qdrant_client import QdrantClient, models
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.service.config import settings  # noqa: E402

BATCH = 512
PAYLOAD_FIELDS = [
    "id", "dieu_id", "doc_code", "doc_name",
    "article", "article_number", "article_title", "chunk_type",
]


def build_vocab(bm25):
    """Map mỗi term -> int index ổn định; lưu để retriever dựng query sparse."""
    vocab = {term: i for i, term in enumerate(sorted(bm25.idf.keys()))}
    with open(settings.bm25_vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"  Saved vocab ({len(vocab):,} terms) -> {settings.bm25_vocab_path}")
    return vocab


def doc_sparse(bm25, vocab, i):
    """Trọng số BM25 phía doc i -> (indices, values) cho Qdrant SparseVector."""
    dl = bm25.doc_len[i]
    denom_const = bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl)
    indices, values = [], []
    for term, tf in bm25.doc_freqs[i].items():
        idx = vocab.get(term)
        if idx is None:
            continue
        w = bm25.idf[term] * (tf * (bm25.k1 + 1)) / (tf + denom_const)
        if w > 0:  # bỏ trọng số âm/0 (idf sàn epsilon) để sparse gọn
            indices.append(idx)
            values.append(float(w))
    return indices, values


def create_collection(client, dim):
    if client.collection_exists(settings.qdrant_collection):
        print(f"  Collection '{settings.qdrant_collection}' đã tồn tại -> xoá tạo lại")
        client.delete_collection(settings.qdrant_collection)
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            "dense": models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
            )
        },
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    print(f"  Created collection '{settings.qdrant_collection}' (dense={dim} + sparse bm25)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Chỉ migrate N điểm đầu (smoke test)")
    args = ap.parse_args()

    print("Loading FAISS index...")
    index = faiss.read_index(settings.faiss_index_path)
    total = index.ntotal if args.limit is None else min(args.limit, index.ntotal)
    dim = index.d
    print(f"  ntotal={index.ntotal:,} dim={dim} -> migrate {total:,}")

    print("Loading BM25...")
    with open(settings.bm25_pickle_path, "rb") as f:
        bm25 = pickle.load(f)
    assert bm25.corpus_size == index.ntotal, (
        f"Lệch số lượng: bm25={bm25.corpus_size} vs faiss={index.ntotal}"
    )
    vocab = build_vocab(bm25)

    print("Connecting Qdrant:", settings.qdrant_url)
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=120)
    create_collection(client, dim)

    print("Migrating...")
    fin = open(settings.corpus_path, encoding="utf-8")
    pbar = tqdm(total=total)
    i = 0
    while i < total:
        n = min(BATCH, total - i)
        dense = index.reconstruct_n(i, n)  # (n, dim) float32, đã normalize
        points = []
        for j in range(n):
            row = i + j
            doc = json.loads(fin.readline())
            ind, val = doc_sparse(bm25, vocab, row)
            payload = {k: doc.get(k) for k in PAYLOAD_FIELDS}
            payload["content"] = (doc.get("content") or "")[:2000]
            points.append(models.PointStruct(
                id=row,
                vector={
                    "dense": dense[j].tolist(),
                    "bm25": models.SparseVector(indices=ind, values=val),
                },
                payload=payload,
            ))
        client.upsert(collection_name=settings.qdrant_collection, points=points, wait=False)
        i += n
        pbar.update(n)
    pbar.close()
    fin.close()

    info = client.get_collection(settings.qdrant_collection)
    print(f"\n✅ Done. Qdrant points = {info.points_count:,}")


if __name__ == "__main__":
    main()
