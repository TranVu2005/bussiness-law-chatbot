"""
Download văn bản pháp luật từ HuggingFace phamhoangf/vietnamese-legal-documents.
Lọc lấy Luật/Nghị định/Thông tư liên quan luật kinh doanh, còn hiệu lực.

Chạy:
  python scripts/download_hf_corpus.py --limit 500
  python scripts/download_hf_corpus.py --limit 500 --dry
"""
import argparse
import json
import re
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from pathlib import Path

HTML_DIR = Path("corpus/raw/html")
META_DIR = Path("corpus/raw/metadata")
HTML_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "phamhoangf/vietnamese-legal-documents"

# Từ khoá liên quan luật kinh doanh (bao gồm các lĩnh vực slide case-study nhắc tới)
KEYWORDS = [
    "doanh nghiệp", "lao động", "thuế", "đầu tư", "thương mại",
    "bảo hiểm", "kế toán", "tài chính", "ngân hàng", "đăng ký",
    "hợp đồng", "cạnh tranh", "phá sản", "chứng khoán", "sở hữu",
    "dân sự", "kinh doanh", "công ty", "hộ kinh doanh", "mua bán",
    "thương nhân", "nhãn hiệu", "bằng sáng chế", "nhượng quyền",
    "bất động sản", "xây dựng", "môi trường", "xuất khẩu", "nhập khẩu",
    "đấu thầu", "quảng cáo", "người tiêu dùng", "hải quan", "việc làm",
    "giá", "phí", "lệ phí", "công đoàn", "giao dịch điện tử",
]

# Loại văn bản ưu tiên (theo tên)
PRIORITY_TYPES = ["luật", "nghị định", "thông tư liên tịch", "thông tư", "pháp lệnh"]


def extract_year(doc_id: str, doc_name: str) -> int:
    m = re.search(r"/(20\d{2})/", doc_id)
    if m: return int(m.group(1))
    m = re.search(r"20\d{2}", doc_name)
    if m: return int(m.group())
    return 0


OLD_PATTERNS = re.compile(r"hđbt|hội đồng bộ trưởng|^\d+[-/]cp$|^\d+[-/]tt$|^\d+[-/]l[-/]", re.I)


def is_relevant(doc_name: str, doc_id: str) -> bool:
    if not doc_name or not doc_id:
        return False
    # Bỏ văn bản cũ (HĐBT, format cũ không có năm)
    if OLD_PATTERNS.search(doc_id):
        return False
    year = extract_year(doc_id, doc_name)
    if year > 0 and year < 2005:
        return False
    name_lower = doc_name.lower()
    return any(kw in name_lower for kw in KEYWORDS)


def is_priority_type(doc_name: str) -> bool:
    name_lower = doc_name.lower()
    return any(name_lower.startswith(t) or f" {t} " in name_lower or f"\n{t}" in name_lower
               for t in PRIORITY_TYPES)


def sanitize_filename(doc_id: str) -> str:
    name = doc_id.strip().replace("/", "-").replace(" ", "-")
    return re.sub(r"[\\:*?\"<>|]", "", name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300, help="Số văn bản tối đa cần download")
    parser.add_argument("--dry", action="store_true", help="Dry-run: không ghi file")
    args = parser.parse_args()

    print(f"Loading dataset {DATASET_ID} (streaming)...")
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    # Đọc danh sách đã có để tránh trùng
    existing = set(f.stem for f in HTML_DIR.glob("*.html"))
    print(f"Existing HTML files: {len(existing)}")

    ok = skip_existing = skip_irrelevant = 0
    seen_ids = set()

    for item in ds:
        if ok >= args.limit:
            break

        meta = item.get("metadata", {})
        doc_id = meta.get("DocIdentity") or ""
        doc_name = meta.get("DocName") or ""
        html = item.get("doc_content", "")

        if not doc_id or not html:
            skip_irrelevant += 1
            continue

        filename = sanitize_filename(doc_id)

        # Bỏ qua đã có
        if filename in existing or filename in seen_ids:
            skip_existing += 1
            continue

        # Lọc theo nội dung liên quan
        if not is_relevant(doc_name, doc_id):
            skip_irrelevant += 1
            continue

        seen_ids.add(filename)

        if args.dry:
            print(f"  [DRY] {doc_id} — {doc_name[:60]}")
            ok += 1
            continue

        # Ghi HTML
        out_html = HTML_DIR / f"{filename}.html"
        out_html.write_text(html, encoding="utf-8", errors="replace")

        # Ghi metadata JSON
        out_meta = META_DIR / f"{filename}.json"
        meta_out = {
            "doc_id":   doc_id,
            "doc_code": doc_id,
            "doc_name": doc_name,
            "filename": filename,
        }
        out_meta.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

        ok += 1
        if ok % 50 == 0:
            print(f"  Downloaded {ok}/{args.limit} ...")

    print(f"\nDone.")
    print(f"  Downloaded: {ok}")
    print(f"  Skipped (existing): {skip_existing}")
    print(f"  Skipped (irrelevant): {skip_irrelevant}")
    print(f"  Total HTML in corpus: {len(list(HTML_DIR.glob('*.html')))}")
    print()
    print("Bước tiếp theo:")
    print("  python scripts/01_parse_html_corpus.py")
    print("  python scripts/08_build_index.py")


if __name__ == "__main__":
    main()