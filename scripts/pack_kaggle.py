"""
Đóng gói dự án thành r2ai-legal.zip để upload lên Kaggle Dataset.

Gom đúng các file pipeline cần, GIỮ nguyên cấu trúc thư mục, bỏ rác
(.venv, __pycache__, *.pdf, logs, outputs, backup_*, embeddings.npy...).

QUAN TRỌNG: mặc định script VERIFY khớp hàng corpus = faiss = bm25 trước khi nén.
Nếu lệch (vd corpus mới + index cũ) sẽ DỪNG để tránh upload data sai → retrieve lệch.

Chạy:
  python scripts/pack_kaggle.py                 # -> r2ai-legal.zip ở gốc dự án (kèm index, có verify)
  python scripts/pack_kaggle.py --out my.zip    # đổi tên file
  python scripts/pack_kaggle.py --no-index      # KHÔNG kèm data/* (notebook tự build trên Kaggle)
  python scripts/pack_kaggle.py --force         # bỏ qua verify khớp hàng (KHÔNG khuyến nghị)

Sau đó: kaggle.com/datasets -> New Dataset (hoặc New Version) -> kéo thả zip -> Add Input vào notebook.
"""
import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Cây thư mục đệ quy đưa vào zip (lọc theo SKIP_DIRS / SKIP_EXT bên dưới)
INCLUDE_TREES = ["src", "scripts"]

# File bắt buộc có (code + dữ liệu nguồn)
INCLUDE_FILES = [
    "datasets/R2AIStage1DATA.json",
    "corpus/corpus/corpus_final.jsonl",
    "requirements.txt",
]

# Index đã build sẵn — kèm để Kaggle bỏ qua bước build (~5-10 phút)
INDEX_FILES = [
    "data/bm25.pkl",
    "data/faiss.index",
    "data/embedding_config.json",
]

# Có thì kèm, không có thì thôi (eval cục bộ + danh sách lọc phạm vi để re-parse giữ scope)
OPTIONAL_FILES = [
    "corpus/corpus/synthetic_qa.json",
    "corpus/corpus/crossdoc_eval.json",
    "data/scope_dropped_codes.json",
]

SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".git"}
SKIP_EXT = {".pyc", ".pyo", ".log"}

CORPUS = ROOT / "corpus/corpus/corpus_final.jsonl"
FAISS = ROOT / "data/faiss.index"
BM25 = ROOT / "data/bm25.pkl"


def iter_tree(rel):
    base = ROOT / rel
    if not base.exists():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if Path(fn).suffix.lower() in SKIP_EXT:
                continue
            p = Path(dirpath) / fn
            yield p, p.relative_to(ROOT).as_posix()


def count_corpus_lines():
    n = 0
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def verify_alignment():
    """Trả về (ok, msg). Đếm corpus, faiss.ntotal, bm25.corpus_size — phải bằng nhau."""
    n = count_corpus_lines()
    try:
        import faiss
        ntotal = faiss.read_index(str(FAISS)).ntotal
    except Exception as e:
        return None, f"Không đọc được faiss.index ({e}). Bỏ qua verify — hãy tự kiểm tra."
    try:
        import pickle
        bm = pickle.load(open(BM25, "rb"))
        bm_n = bm.corpus_size
    except Exception as e:
        return None, f"Không đọc được bm25.pkl ({e}). Bỏ qua verify — hãy tự kiểm tra."

    ok = n == ntotal == bm_n
    msg = (f"corpus={n:,} | faiss={ntotal:,} | bm25={bm_n:,}  ->  "
           f"{'KHỚP ✅' if ok else 'LỆCH ❌ (đừng đóng gói — rebuild lại index cho khớp corpus)'}")
    return ok, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="r2ai-legal.zip")
    ap.add_argument("--no-index", action="store_true",
                    help="không kèm data/* (notebook sẽ tự build index)")
    ap.add_argument("--force", action="store_true",
                    help="bỏ qua verify khớp hàng (KHÔNG khuyến nghị)")
    args = ap.parse_args()

    out_path = (ROOT / args.out).resolve()
    include_index = not args.no_index

    # 1) Verify khớp hàng (chỉ khi kèm index)
    if include_index:
        if not CORPUS.exists():
            print(f"THIẾU {CORPUS.relative_to(ROOT)}"); sys.exit(1)
        ok, msg = verify_alignment()
        print("Khớp hàng:", msg)
        if ok is False and not args.force:
            print("\nDỪNG: corpus và index không khớp số dòng. Sửa bằng một trong:")
            print("  • python scripts/08_build_index.py            (rebuild cả BM25 + FAISS)")
            print("  • python scripts/08b_build_faiss.py           (chỉ FAISS, nếu BM25 đã khớp)")
            print("  • python scripts/pack_kaggle.py --force       (đóng gói bất chấp — KHÔNG khuyến nghị)")
            print("  • python scripts/pack_kaggle.py --no-index    (để Kaggle tự build từ corpus)")
            sys.exit(2)

    # 2) Gom file
    files = []  # (abs_path, arcname)
    for tree in INCLUDE_TREES:
        files.extend(iter_tree(tree))

    required = list(INCLUDE_FILES) + (INDEX_FILES if include_index else [])
    missing = []
    for rel in required:
        p = ROOT / rel
        if p.exists():
            files.append((p, p.relative_to(ROOT).as_posix()))
        else:
            missing.append(rel)

    for rel in OPTIONAL_FILES:
        p = ROOT / rel
        if p.exists():
            files.append((p, p.relative_to(ROOT).as_posix()))

    if missing:
        print("\nTHIẾU các file bắt buộc:")
        for m in missing:
            print(f"  - {m}")
        if any(m.startswith("data/") for m in missing):
            print("\nGợi ý: build index trước (python scripts/08_build_index.py) "
                  "hoặc dùng --no-index để Kaggle tự build.")
        sys.exit(1)

    # 3) Loại trùng (giữ thứ tự)
    seen, uniq = set(), []
    for p, arc in files:
        if arc not in seen:
            seen.add(arc)
            uniq.append((p, arc))

    # 4) Nén
    total = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p, arc in uniq:
            z.write(p, arcname=arc)
            total += p.stat().st_size

    size_mb = out_path.stat().st_size / 1e6
    print(f"\nĐã đóng gói {len(uniq)} file ({total/1e6:.0f}MB gốc) -> "
          f"{out_path.name} ({size_mb:.0f}MB nén)")
    print(f"  Vị trí: {out_path}")
    if not include_index:
        print("  (KHÔNG kèm index — notebook cell 4 sẽ tự build trên Kaggle)")
    print("\nTiếp theo: kaggle.com/datasets -> New Dataset (hoặc New Version) "
          "-> kéo thả zip -> Add Input vào notebook r2ai-legal-chatbot.")


if __name__ == "__main__":
    main()
