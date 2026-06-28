"""
Xóa các văn bản trong data/scope_dropped_codes.json khỏi corpus + index HIỆN TẠI.

Dùng khi đã THÊM mã mới vào scope_dropped_codes.json (vd nhóm Hợp tác xã) và muốn
áp ngay lên corpus/index đang có mà KHÔNG re-parse, KHÔNG encode lại GPU:
- FAISS: reconstruct vector cũ rồi lọc (giữ embeddings hiện tại, cập nhật embeddings.npy).
- BM25: re-tokenize phần giữ lại.
Chỉ xóa các mã CÓ trong corpus (mã đã xóa từ trước sẽ bị bỏ qua).

Chạy: PYTHONIOENCODING=utf-8 python scripts/apply_dropped.py
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from underthesea import word_tokenize

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = r"d:\GitHub\bussiness-law-chatbot"
CORPUS = os.path.join(ROOT, "corpus", "corpus", "corpus_final.jsonl")
FAISS = os.path.join(ROOT, "data", "faiss.index")
BM25 = os.path.join(ROOT, "data", "bm25.pkl")
EMB = os.path.join(ROOT, "data", "embeddings.npy")
DROPPED = os.path.join(ROOT, "data", "scope_dropped_codes.json")


def norm(c):
    return (c or "").lstrip("'").strip()


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    remove = set(json.load(open(DROPPED, encoding="utf-8")))
    log(f"[dropped] {len(remove)} mã trong scope_dropped_codes.json")

    idx = faiss.read_index(FAISS)
    N = idx.ntotal
    lines = [l for l in open(CORPUS, encoding="utf-8").read().splitlines() if l.strip()]
    assert len(lines) == N, f"corpus {len(lines)} != faiss {N}"
    xb = idx.reconstruct_n(0, N)
    log(f"[load] {N} chunk, reconstruct {xb.shape}")

    keep_rows, keep_docs = [], []
    hit = {}
    for i, line in enumerate(lines):
        code = norm(json.loads(line).get("doc_code"))
        if code in remove:
            hit[code] = hit.get(code, 0) + 1
            continue
        keep_rows.append(i)
        keep_docs.append(line)
    keepN = len(keep_rows)
    log(f"[filter] giữ {keepN}/{N} (xóa {N-keepN} chunk, {len(hit)} VB có mặt trong corpus)")
    for c, n in sorted(hit.items(), key=lambda x: -x[1]):
        log(f"         - {c}: {n}")

    if keepN == N:
        log("Không có mã nào trong corpus để xóa — thoát.")
        return

    xb2 = xb[keep_rows]
    new = faiss.IndexFlatIP(xb2.shape[1])
    new.add(xb2)
    faiss.write_index(new, FAISS)
    np.save(EMB, xb2)
    log(f"[faiss] {new.ntotal} vector + embeddings.npy {xb2.shape}")

    with open(CORPUS, "w", encoding="utf-8") as f:
        for line in keep_docs:
            f.write(line + "\n")
    log(f"[corpus] {keepN} dòng")

    log("[bm25] tokenize ...")
    tok = []
    for j, line in enumerate(keep_docs):
        tok.append(word_tokenize(json.loads(line)["text_for_embedding"], format="text").split())
        if (j + 1) % 20000 == 0:
            log(f"   {j+1}/{keepN}")
    pickle.dump(BM25Okapi(tok), open(BM25, "wb"))
    log(f"[bm25] {keepN} doc")
    log(f"=== XONG {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
