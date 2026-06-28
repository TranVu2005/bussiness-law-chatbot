"""
Áp dụng lọc phạm vi: XÓA các văn bản có decision = DROP hoặc REVIEW trong
outputs/corpus_scope_review.csv khỏi corpus + index.

- Backup trước khi ghi đè.
- FAISS: reconstruct vector cũ rồi lọc (KHÔNG encode lại GPU).
- BM25: re-tokenize phần giữ lại.
- Ghi data/scope_dropped_codes.json để 01_parse_html_corpus.py giữ phạm vi khi re-parse.

Chạy: PYTHONIOENCODING=utf-8 python scripts/scope_apply.py
"""
import csv
import json
import os
import pickle
import shutil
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
CFG = os.path.join(ROOT, "data", "embedding_config.json")
CSV = os.path.join(ROOT, "outputs", "corpus_scope_review.csv")
DROPPED_JSON = os.path.join(ROOT, "data", "scope_dropped_codes.json")

DROP_DECISIONS = {"DROP", "REVIEW"}


def norm_code(c):
    return (c or "").lstrip("'").strip()


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log("=== ÁP DỤNG LỌC PHẠM VI (xóa DROP+REVIEW) ===")

    # tập mã cần xóa
    remove = set()
    for r in csv.DictReader(open(CSV, encoding="utf-8-sig")):
        if r["decision"] in DROP_DECISIONS:
            remove.add(norm_code(r["doc_code"]))
    log(f"[csv] {len(remove)} văn bản đánh dấu xóa")

    # backup
    ts = time.strftime("%Y%m%d_%H%M%S")
    bk = os.path.join(ROOT, "data", f"backup_scope_{ts}")
    os.makedirs(bk, exist_ok=True)
    for p in (CORPUS, FAISS, BM25, CFG):
        shutil.copy2(p, os.path.join(bk, os.path.basename(p)))
    log(f"[backup] -> {bk}")

    # faiss + corpus
    idx = faiss.read_index(FAISS)
    N = idx.ntotal
    lines = [l for l in open(CORPUS, encoding="utf-8").read().splitlines() if l.strip()]
    assert len(lines) == N, f"corpus {len(lines)} != faiss {N}"
    log(f"[load] {N} chunk, dim={idx.d}")
    xb = idx.reconstruct_n(0, N)
    log(f"[reconstruct] {xb.shape}")

    keep_rows, keep_docs = [], []
    removed_chunks = 0
    removed_codes = set()
    for i, line in enumerate(lines):
        c = json.loads(line)
        code = norm_code(c.get("doc_code"))
        if code in remove:
            removed_chunks += 1
            removed_codes.add(code)
            continue
        keep_rows.append(i)
        keep_docs.append((line, c))
    keepN = len(keep_rows)
    log(f"[filter] giữ {keepN}/{N} (xóa {removed_chunks} chunk, {len(removed_codes)} VB)")

    # faiss mới từ vector cũ
    xb2 = xb[keep_rows]
    new = faiss.IndexFlatIP(xb2.shape[1])
    new.add(xb2)
    faiss.write_index(new, FAISS)
    np.save(EMB, xb2)
    log(f"[faiss] {new.ntotal} vector + embeddings.npy {xb2.shape}")

    # corpus mới
    with open(CORPUS, "w", encoding="utf-8") as f:
        for line, _ in keep_docs:
            f.write(line + "\n")
    log(f"[corpus] {keepN} dòng")

    # bm25 mới
    log("[bm25] tokenize ...")
    tok = []
    for j, (_, c) in enumerate(keep_docs):
        tok.append(word_tokenize(c["text_for_embedding"], format="text").split())
        if (j + 1) % 20000 == 0:
            log(f"   {j+1}/{keepN}")
    bm = BM25Okapi(tok)
    with open(BM25, "wb") as f:
        pickle.dump(bm, f)
    log(f"[bm25] {keepN} doc")

    # persist danh sách đã xóa cho 01_parse
    json.dump(sorted(removed_codes), open(DROPPED_JSON, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log(f"[persist] {DROPPED_JSON}")

    log(f"=== XONG {time.time()-t0:.0f}s | backup {bk} ===")


if __name__ == "__main__":
    main()
