"""
Cổng KIỂM TRA corpus_final.jsonl SAU `01_parse_html_corpus.py`, TRƯỚC `08_build_index.py`.

Vì sao: build index (08) đắt (encode trên GPU ~30-90'), đừng build rồi mới phát hiện
doc_name cụt / doc_code sai định dạng. Script này PASS/FAIL nhanh để chặn lỗi sớm.

Kiểm tra:
  1. doc_name — % bắt đầu bằng loại VB hợp lệ (Luật/Bộ luật/Pháp lệnh/Nghị định/
     Thông tư/Nghị quyết...). FAIL nếu tỉ lệ tên cụt vượt ngưỡng -> dừng, sửa loader.
  2. doc_code — regex định dạng `số/năm/loại` (vd 04/2017/QH14, 80/2021/NĐ-CP).
  3. Thống kê — #VB, #điều, phân bố chunk_type + loại VB; in 10 mẫu doc_code|doc_name.
  4. Rà nhiễu — liệt kê title chứa "thí điểm/đề án/địa phương/song phương" còn sót.

Chạy: python scripts/02_validate_corpus.py
Exit code 0 = PASS (được phép build 08); 1 = FAIL (sửa rồi chạy lại).
"""
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

CORPUS_PATH = Path("corpus/corpus/corpus_final.jsonl")

# Loại VB hợp lệ làm tiền tố doc_name (khớp make_doc_name trong loader).
VALID_DOC_TYPES = [
    "Bộ luật", "Luật", "Pháp lệnh", "Nghị định", "Nghị quyết",
    "Thông tư liên tịch", "Thông tư", "Sắc lệnh", "Quyết định", "Chỉ thị",
]
# "Bộ luật" trước "Luật", "Thông tư liên tịch" trước "Thông tư" — match dài nhất trước.
VALID_DOC_TYPES.sort(key=len, reverse=True)

# doc_code dạng số/năm/ký hiệu-loại: 04/2017/QH14, 80/2021/NĐ-CP, 200/2014/TT-BTC
DOC_CODE_RE = re.compile(r"^\d+[A-Za-zĐđ]*/\d{4}/[A-Za-zĐđ0-9\-]+$")

# Ngưỡng cổng
MIN_DOCNAME_OK_RATE = 0.95   # ≥95% doc_name phải có tiền tố loại VB hợp lệ
MIN_DOCCODE_OK_RATE = 0.90   # ≥90% doc_code đúng định dạng số/năm/loại

NOISE_PATTERNS = ["thí điểm", "đề án", "song phương",
                  "việt nam - hàn quốc", "việt nam – hàn quốc"]


def docname_has_valid_type(doc_name: str) -> bool:
    t = (doc_name or "").strip().lower()
    return any(t.startswith(dt.lower() + " ") or t == dt.lower() for dt in VALID_DOC_TYPES)


def main():
    if not CORPUS_PATH.exists():
        print(f"FAIL: không thấy {CORPUS_PATH} — chạy 01_parse_html_corpus.py trước.")
        sys.exit(1)

    # Gom theo VB (doc_code) để thống kê mức văn bản, và theo điều (dieu).
    docs = {}                 # doc_code -> doc_name
    dieu_ids = set()
    chunk_types = Counter()
    doc_types_by_name = Counter()  # tiền tố loại suy ra từ doc_name
    bad_docname = []          # (doc_code, doc_name)
    bad_doccode = []          # doc_code
    noise_hits = []           # doc_name chứa pattern nhiễu
    n_chunks = 0

    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            n_chunks += 1
            chunk_types[c.get("chunk_type", "?")] += 1

            doc_code = (c.get("doc_code") or "").strip()
            doc_name = (c.get("doc_name") or "").strip()
            dieu_id = c.get("dieu_id") or c.get("id")
            if dieu_id:
                dieu_ids.add(dieu_id)

            if doc_code not in docs:
                docs[doc_code] = doc_name
                # Phân loại theo tiền tố loại từ doc_name
                prefix = next((dt for dt in VALID_DOC_TYPES
                               if doc_name.lower().startswith(dt.lower())), "(không rõ)")
                doc_types_by_name[prefix] += 1
                if not docname_has_valid_type(doc_name):
                    bad_docname.append((doc_code, doc_name))
                if not DOC_CODE_RE.match(doc_code):
                    bad_doccode.append(doc_code)
                low = doc_name.lower()
                if any(p in low for p in NOISE_PATTERNS):
                    noise_hits.append(doc_name)

    n_docs = len(docs)
    n_dieu = len(dieu_ids)
    docname_ok_rate = 1.0 - len(bad_docname) / max(n_docs, 1)
    doccode_ok_rate = 1.0 - len(bad_doccode) / max(n_docs, 1)

    # ── Thống kê ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("THỐNG KÊ CORPUS")
    print("=" * 60)
    print(f"  #chunk          : {n_chunks:,}")
    print(f"  #văn bản (code) : {n_docs:,}")
    print(f"  #điều (dieu_id) : {n_dieu:,}")
    print("\n  Phân bố chunk_type:")
    for ct, cnt in chunk_types.most_common():
        print(f"    {ct:10s}: {cnt:,}")
    print("\n  Phân bố loại VB (theo tiền tố doc_name):")
    for dt, cnt in doc_types_by_name.most_common():
        print(f"    {dt:22s}: {cnt:,}")

    print("\n  10 mẫu doc_code | doc_name:")
    for code, name in list(docs.items())[:10]:
        print(f"    {code:22s} | {name}")

    # ── Cổng PASS/FAIL ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CỔNG KIỂM TRA")
    print("=" * 60)
    failed = False

    print(f"\n[1] doc_name có tiền tố loại VB: {docname_ok_rate*100:.1f}% "
          f"(ngưỡng ≥{MIN_DOCNAME_OK_RATE*100:.0f}%)")
    if docname_ok_rate < MIN_DOCNAME_OK_RATE:
        failed = True
        print(f"    ✗ FAIL — {len(bad_docname)} VB doc_name cụt/không có loại. Mẫu:")
        for code, name in bad_docname[:15]:
            print(f"        {code:22s} | {name!r}")
        print("    → SỬA make_doc_name trong scripts/00_load_corpus_hf.py, nạp lại; KHÔNG build 08.")
    else:
        print("    ✓ PASS")
        if bad_docname:
            print(f"    (còn {len(bad_docname)} mẫu lệ ngoại, rà tay nếu muốn)")

    print(f"\n[2] doc_code đúng định dạng số/năm/loại: {doccode_ok_rate*100:.1f}% "
          f"(ngưỡng ≥{MIN_DOCCODE_OK_RATE*100:.0f}%)")
    if doccode_ok_rate < MIN_DOCCODE_OK_RATE:
        failed = True
        print(f"    ✗ FAIL — {len(bad_doccode)} doc_code sai định dạng. Mẫu:")
        for code in bad_doccode[:15]:
            print(f"        {code!r}")
    else:
        print("    ✓ PASS")
        if bad_doccode:
            print(f"    (còn {len(bad_doccode)} doc_code lạ, mẫu: {bad_doccode[:5]})")

    print(f"\n[3] Rà nhiễu (thí điểm/đề án/song phương): {len(noise_hits)} VB còn sót")
    if noise_hits:
        for name in noise_hits[:20]:
            print(f"        ⚠ {name}")
        print("    → cân nhắc bổ sung EXCLUDE_TITLE trong loader (KHÔNG fail cổng).")

    print("\n" + "=" * 60)
    if failed:
        print("KẾT QUẢ: ✗ FAIL — sửa loader rồi chạy lại 00→01→02. KHÔNG build 08.")
        sys.exit(1)
    print("KẾT QUẢ: ✓ PASS — được phép chạy scripts/08_build_index.py")
    sys.exit(0)


if __name__ == "__main__":
    main()
