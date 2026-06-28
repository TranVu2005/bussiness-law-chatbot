"""
Chuẩn hóa metadata corpus: với mỗi HTML thiếu metadata JSON (hoặc metadata generic),
tra doc_code + doc_name chuẩn từ corpus/raw/hf/metadata.parquet rồi ghi lại.

Sửa lỗi doc_code dạng "17/2023/ND CP" → "17/2023/NĐ-CP" và tên generic "Văn bản X".

Chạy: python scripts/fix_metadata.py
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

HTML_DIR = Path("corpus/raw/html")
META_DIR = Path("corpus/raw/metadata")
PARQUET  = Path("corpus/raw/hf/metadata.parquet")

TYPE_MAP = {
    "Luật": "law", "Nghị định": "decree", "Thông tư": "circular",
    "Thông tư liên tịch": "joint_circular", "Pháp lệnh": "ordinance",
    "Nghị quyết": "resolution", "Quyết định": "decision",
}


def strip_accents(s: str) -> str:
    s = s.replace("Đ", "D").replace("đ", "d")  # đ/Đ không phân rã qua NFD
    nfkd = unicodedata.normalize("NFD", s)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


def norm_key(code: str) -> str:
    """Chuẩn hóa code để so khớp: bỏ dấu, lowercase, bỏ ký tự không chữ-số."""
    return re.sub(r"[^a-z0-9]", "", strip_accents(code).lower())


def main():
    df = pd.read_parquet(PARQUET, columns=["so_ky_hieu", "title", "loai_van_ban"])
    df = df.dropna(subset=["so_ky_hieu"])
    # Lookup theo norm_key → (so_ky_hieu chuẩn, title, loai)
    lookup = {}
    for _, r in df.iterrows():
        k = norm_key(str(r["so_ky_hieu"]))
        if k and k not in lookup:
            lookup[k] = (str(r["so_ky_hieu"]), str(r["title"]), str(r["loai_van_ban"]))

    fixed, skipped, unmatched = 0, 0, []

    for html_path in sorted(HTML_DIR.glob("*.html")):
        stem = html_path.stem
        meta_path = META_DIR / f"{stem}.json"

        # Metadata hiện có và đã chuẩn → bỏ qua
        if meta_path.exists():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            code, name = m.get("doc_code", ""), m.get("doc_name", "")
            bad = (" " in code) or name.startswith("Văn bản") or not name or not code
            if not bad:
                skipped += 1
                continue

        # Tra parquet bằng norm_key của filename stem
        k = norm_key(stem)
        match = lookup.get(k)
        if not match:
            unmatched.append(stem)
            continue

        so_ky_hieu, title, loai = match
        meta_out = {
            "doc_id":   so_ky_hieu,
            "doc_code": so_ky_hieu,
            "doc_name": title,
            "doc_type": TYPE_MAP.get(loai, "other"),
            "filename": stem,
        }
        meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  FIXED {stem} → {so_ky_hieu} | {title[:55]}")
        fixed += 1

    print(f"\nFixed: {fixed}  |  Already OK: {skipped}  |  Unmatched: {len(unmatched)}")
    if unmatched:
        print("Unmatched (cần xử lý thủ công):")
        for u in unmatched:
            print(f"  {u}")


if __name__ == "__main__":
    main()
