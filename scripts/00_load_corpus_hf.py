"""
Nạp văn bản pháp luật từ HF dataset `th1nhng0/vietnamese-legal-documents`,
LỌC THEO HIỆU LỰC, rồi ghi ra corpus/raw/html + corpus/raw/metadata để
`scripts/01_parse_html_corpus.py` chunk thành corpus_final.jsonl.

Vì sao: corpus cũ chỉ 266 VB (thiếu phủ → recall ~0.30). Dataset này có
153k VB kèm trường `tinh_trang_hieu_luc` → mở rộng phủ MÀ vẫn đảm bảo còn hiệu lực.

Cấu trúc dataset (đã kiểm chứng bằng scripts/inspect_hf_schema.py):
  config `metadata` (153.420): id, so_ky_hieu, title, loai_van_ban, linh_vuc,
                               ngay_ban_hanh, ngay_co_hieu_luc, tinh_trang_hieu_luc, ...
  config `content`  (178.665): id (== metadata.id), content_html
  -> join theo `id`. VB chỉ có PDF (không HTML) sẽ tự bị bỏ.

LỌC NHIỀU TẦNG (tối ưu cho doanh nghiệp/SMEs):
  1. Hiệu lực  : tinh_trang_hieu_luc ∈ KEEP_STATUS; VBHN (văn bản hợp nhất, status
                 thường rỗng = bản hợp nhất hiện hành) cũng GIỮ trừ khi hết hiệu lực toàn bộ
  2. Loại VB   : loai_van_ban ∈ KEEP_TYPES (quy phạm; --no-nghiquyet để bỏ Nghị quyết)
  2b.Cấp tỉnh : LOẠI HĐND/UBND (gold là VB trung ương) — giữ lại bằng --keep-local
  3. Năm       : ngay_ban_hanh >= --min-year (mặc định 2005)
  4. Chủ đề    : title khớp KEYWORDS (linh_vuc đa phần rỗng) — Luật/Bộ luật/Pháp lệnh
                 KHÔNG lọc chủ đề (giữ cả luật sửa đổi nhiều luật); tắt hẳn bằng --no-topic
  5. Dedup     : trùng so_ky_hieu giữ bản ngày ban hành mới nhất

Chạy (cần internet + thư viện `datasets`):
  python scripts/00_load_corpus_hf.py --fresh              # nạp đầy đủ, xoá html cũ
  python scripts/00_load_corpus_hf.py --limit 300          # test nhanh 300 VB
  python scripts/00_load_corpus_hf.py --no-topic --fresh   # bỏ lọc chủ đề (phủ tối đa)
Sau đó:
  python scripts/01_parse_html_corpus.py
  python scripts/08_build_index.py
"""
import argparse
import io
import json
import re
import shutil
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HF_DATASET = "th1nhng0/vietnamese-legal-documents"
HTML_DIR = Path("corpus/raw/html")
META_DIR = Path("corpus/raw/metadata")

# Tầng 1 — hiệu lực giữ lại
KEEP_STATUS = {"Còn hiệu lực", "Hết hiệu lực một phần"}

# Tầng 2 — loại văn bản quy phạm (bỏ Quyết định/Chỉ thị/Công văn hành chính, Sắc lệnh cũ)
KEEP_TYPES = {
    "Luật", "Bộ luật", "Pháp lệnh", "Nghị định",
    "Thông tư", "Thông tư liên tịch", "Nghị quyết",
}

# Văn bản lập pháp gốc (số ít, gần như đều đáng giữ): KHÔNG lọc chủ đề để
# không bỏ sót "luật sửa đổi nhiều luật" có title chung chung.
PRIMARY_TYPES = {"Luật", "Bộ luật", "Pháp lệnh"}

# Tầng 2b — nhận diện văn bản CẤP TỈNH/ĐỊA PHƯƠNG để loại (gold là VB trung ương)
PROVINCIAL_RE = re.compile(r"H[ĐD]ND|UBND", re.I)  # mã VB: NQ-HĐND, QĐ-UBND...


def is_provincial(so_ky_hieu: str, co_quan: str) -> bool:
    if PROVINCIAL_RE.search(so_ky_hieu or ""):
        return True
    # "Ủy ban nhân dân ...", "Hội đồng nhân dân ..." (cấp tỉnh/huyện)
    return "nhân dân" in (co_quan or "").lower()

# Tầng 3 — từ khoá chủ đề, SIẾT cho doanh nghiệp/SMEs (khớp trên title; linh_vuc đa phần rỗng).
# Bỏ các từ quá rộng gây nhiễu ("giá", "phí", "lệ phí", "vốn", "xây dựng",
# "môi trường", "logistics", "tài chính"...) — chỉ giữ lĩnh vực một SME thực sự đụng tới.
KEYWORDS = [
    # Doanh nghiệp & tổ chức kinh doanh
    "doanh nghiệp", "doanh nghiệp nhỏ và vừa", "hỗ trợ doanh nghiệp",
    "công ty", "kinh doanh", "hộ kinh doanh", "hợp tác xã",
    "đăng ký doanh nghiệp", "khởi nghiệp", "cổ phần", "góp vốn điều lệ", "góp vốn",
    # Đầu tư
    "đầu tư",
    # Thuế - kế toán
    "thuế", "kế toán", "kiểm toán", "hóa đơn",
    # Lao động - BHXH
    "lao động", "bảo hiểm xã hội", "việc làm", "tiền lương", "công đoàn",
    # Hợp đồng - thương mại - dân sự
    "hợp đồng", "thương mại", "dân sự", "thương nhân",
    # Cạnh tranh - rút lui thị trường
    "cạnh tranh", "phá sản", "giải thể",
    # Sở hữu trí tuệ
    "sở hữu trí tuệ", "nhãn hiệu", "nhượng quyền thương mại",
    # Tài chính doanh nghiệp - tín dụng - chứng khoán
    "ngân hàng", "tín dụng", "chứng khoán",
    # Hoạt động kinh doanh đặc thù
    "xuất khẩu", "nhập khẩu", "hải quan", "đấu thầu", "quảng cáo",
    "người tiêu dùng", "giao dịch điện tử", "thương mại điện tử",
]


# Tầng 4 — denylist title nhỏ, BẢO THỦ: chỉ nhắm VB siêu hẹp/song phương/đề án
# địa phương từng lọt qua keyword (vd Vườn ươm Việt Nam - Hàn Quốc). KHÔNG mở rộng
# danh sách này để tránh rớt văn bản gold.
EXCLUDE_TITLE = ["thí điểm", "việt nam - hàn quốc", "việt nam – hàn quốc"]


def make_doc_name(loai: str, title: str) -> str:
    """Dựng doc_name dạng "Loại + Trích yếu" khớp định dạng corpus cũ/gold.

    title của th1nhng0 thường CHỈ là trích yếu ("hỗ trợ doanh nghiệp nhỏ và vừa")
    -> tiền tố loại VB + viết hoa chữ đầu => "Luật Hỗ trợ doanh nghiệp nhỏ và vừa".
    Nếu title đã bắt đầu bằng loại (vd "Sắc lệnh ...", "Nghị quyết ...") thì giữ nguyên.
    """
    t = (title or "").strip()
    loai = (loai or "").strip()
    if not t:
        return loai
    if not loai:
        return t
    if t.lower().startswith(loai.lower()):
        return t
    return f"{loai} {t[0].upper()}{t[1:]}"


def title_excluded(title: str) -> bool:
    t = (title or "").lower()
    return any(x in t for x in EXCLUDE_TITLE)


def sanitize_filename(s: str) -> str:
    s = (s or "").strip().replace("/", "-").replace(" ", "-")
    return re.sub(r"[\\:*?\"<>|]+", "", s) or "novb"


def parse_date(s: str) -> str:
    """DD/MM/YYYY -> YYYYMMDD để so sánh; rỗng -> '0'."""
    if not s:
        return "0"
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return f"{m.group(3)}{int(m.group(2)):02d}{int(m.group(1)):02d}"
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return f"{m.group(1)}{m.group(2)}{m.group(3)}"
    return "0"


def title_matches(title: str) -> bool:
    t = (title or "").lower()
    return any(kw in t for kw in KEYWORDS)


def _find_parquet(prefix):
    """Tìm (các) file parquet của 1 config trên HF repo, vd 'data/metadata'."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(HF_DATASET, repo_type="dataset")
    hits = [f for f in files if f.startswith(prefix) and f.endswith(".parquet")]
    if not hits:
        raise FileNotFoundError(f"Không thấy parquet cho prefix {prefix!r}")
    return sorted(hits)


def _download(files):
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(HF_DATASET, f, repo_type="dataset") for f in files]


def collect_valid_metadata(limit, use_topic, min_year, keep_types, drop_local):
    """Pass 1: đọc parquet config `metadata`, lọc, trả về dict id -> meta (dedup so_ky_hieu)."""
    import pyarrow.parquet as pq

    print(f"[1/3] Tải + quét metadata, lọc năm>={min_year}/hiệu lực/loại/"
          f"{'bỏ tỉnh/' if drop_local else ''}chủ đề ...")
    cols = ["id", "so_ky_hieu", "title", "loai_van_ban", "linh_vuc", "nganh",
            "ngay_ban_hanh", "tinh_trang_hieu_luc", "co_quan_ban_hanh"]
    paths = _download(_find_parquet("data/metadata"))

    by_id = {}
    best_for_code = {}   # so_ky_hieu -> (date_key, id) để dedup giữ bản mới nhất
    n = skip_status = skip_type = skip_topic = skip_year = skip_local = skip_deny = 0
    stop = False

    for path in paths:
        if stop:
            break
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4000, columns=cols):
            for row in batch.to_pylist():
                n += 1
                if n % 20000 == 0:
                    print(f"   ...đã quét {n:,} | giữ {len(by_id):,}")

                loai = (row.get("loai_van_ban") or "").strip()
                if loai not in keep_types:
                    skip_type += 1
                    continue
                so = (row.get("so_ky_hieu") or "").strip()
                status = (row.get("tinh_trang_hieu_luc") or "").strip()
                # Tầng 1 — hiệu lực. VBHN (văn bản hợp nhất) thường bỏ TRỐNG status
                # nhưng là bản hợp nhất hiện hành (nguồn tốt nhất cho QA) -> giữ,
                # trừ khi ghi rõ "Hết hiệu lực toàn bộ".
                is_vbhn = "VBHN" in so.upper()
                status_ok = status in KEEP_STATUS or (is_vbhn and status != "Hết hiệu lực toàn bộ")
                if not status_ok:
                    skip_status += 1
                    continue
                if drop_local and is_provincial(so, row.get("co_quan_ban_hanh") or ""):
                    skip_local += 1
                    continue
                title = (row.get("title") or "").strip()
                # Luật/Bộ luật/Pháp lệnh: giữ hết (kể cả luật sửa đổi tên chung chung);
                # chỉ lọc chủ đề với Nghị định/Thông tư/Nghị quyết (số lượng lớn).
                if use_topic and loai not in PRIMARY_TYPES and not title_matches(title):
                    skip_topic += 1
                    continue
                # Tầng 4 — denylist nhỏ (sau keyword): loại VB siêu hẹp/song phương
                if title_excluded(title):
                    skip_deny += 1
                    continue

                issued = row.get("ngay_ban_hanh") or ""
                dkey = parse_date(issued)
                year = int(dkey[:4]) if dkey != "0" else 0
                if min_year and (year == 0 or year < min_year):
                    skip_year += 1
                    continue

                doc_id = str(row["id"])  # META id=int64, CONTENT id=large_string -> ép str
                meta = {
                    "id": doc_id,
                    "doc_code": so,
                    "doc_name": make_doc_name(loai, title),
                    "doc_type": loai,
                    "domain": (row.get("linh_vuc") or "") or (row.get("nganh") or ""),
                    "status": status,
                    "issued": issued,
                }

                # Dedup theo so_ky_hieu: giữ ngày ban hành mới nhất
                if so:
                    prev = best_for_code.get(so)
                    if prev and prev[0] >= dkey:
                        continue
                    if prev:
                        by_id.pop(prev[1], None)
                    best_for_code[so] = (dkey, doc_id)

                by_id[doc_id] = meta
                if limit and len(by_id) >= limit:
                    print(f"   (đạt --limit {limit}, dừng quét metadata)")
                    stop = True
                    break
            if stop:
                break

    print(f"   Tổng quét: {n:,}")
    print(f"   Bỏ - hết hiệu lực: {skip_status:,} | sai loại: {skip_type:,} | "
          f"cấp tỉnh: {skip_local:,} | cũ (<{min_year}): {skip_year:,} | "
          f"lệch chủ đề: {skip_topic:,} | denylist: {skip_deny:,}")
    print(f"   => GIỮ {len(by_id):,} văn bản hợp lệ")
    return by_id


def write_html_and_meta(valid):
    """Pass 2: đọc parquet config `content`, ghi HTML + metadata cho các id hợp lệ."""
    import pyarrow.parquet as pq

    print(f"[2/3] Tải + quét content, ghi HTML cho {len(valid):,} VB hợp lệ ...")
    paths = _download(_find_parquet("data/content"))

    HTML_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    written = no_html = 0
    used_names = set()
    seen_ids = set()
    target = set(valid.keys())

    for path in paths:
        if len(seen_ids) >= len(target):
            break
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["id", "content_html"]):
            for row in batch.to_pylist():
                doc_id = str(row["id"])  # META id=int64, CONTENT id=large_string -> ép str
                if doc_id not in target or doc_id in seen_ids:
                    continue
                html = row.get("content_html") or ""
                if not html.strip():
                    no_html += 1
                    continue
                seen_ids.add(doc_id)

                meta = valid[doc_id]
                # filename = mã VB + id (duy nhất, khớp giữa html & metadata)
                base = sanitize_filename(meta["doc_code"])
                fname = f"{base}__{doc_id}"
                if fname in used_names:
                    fname = f"{base}__{doc_id}_{written}"
                used_names.add(fname)

                (HTML_DIR / f"{fname}.html").write_text(html, encoding="utf-8", errors="replace")
                (META_DIR / f"{fname}.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                written += 1
                if written % 1000 == 0:
                    print(f"   ...ghi {written:,}")

    missing = len(target) - written - no_html
    print(f"   Đã ghi: {written:,} HTML | bỏ (không HTML/PDF-only): {no_html:,} | thiếu trong content: {missing:,}")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="giới hạn số VB (test)")
    ap.add_argument("--min-year", type=int, default=2005,
                    help="chỉ giữ VB ban hành từ năm này (mặc định 2005; 0 = không lọc)")
    ap.add_argument("--no-topic", action="store_true", help="bỏ lọc chủ đề (phủ tối đa)")
    ap.add_argument("--keep-local", action="store_true",
                    help="GIỮ cả VB cấp tỉnh (HĐND/UBND); mặc định LOẠI")
    ap.add_argument("--no-nghiquyet", action="store_true",
                    help="loại luôn 'Nghị quyết' khỏi loại VB giữ lại")
    ap.add_argument("--fresh", action="store_true", help="xoá raw/html + raw/metadata cũ trước")
    args = ap.parse_args()

    keep_types = set(KEEP_TYPES)
    if args.no_nghiquyet:
        keep_types.discard("Nghị quyết")

    if args.fresh:
        for d in (HTML_DIR, META_DIR):
            if d.exists():
                shutil.rmtree(d)
        print("Đã xoá raw/html + raw/metadata cũ (--fresh).")

    valid = collect_valid_metadata(args.limit, use_topic=not args.no_topic,
                                   min_year=args.min_year, keep_types=keep_types,
                                   drop_local=not args.keep_local)
    if not valid:
        print("Không có VB hợp lệ — nới bộ lọc (vd --no-topic) rồi thử lại.")
        sys.exit(1)

    n = write_html_and_meta(valid)

    print(f"\n[3/3] Xong. {n:,} HTML trong {HTML_DIR}")
    print(f"Đạt ngưỡng ≥2000 VB: {'✓' if n >= 2000 else f'✗ ({n}/2000) — cân nhắc --no-topic'}")
    print("\nBước tiếp theo:")
    print("  python scripts/01_parse_html_corpus.py   # chunk đa hạt -> corpus_final.jsonl")
    print("  python scripts/08_build_index.py          # build BM25 + FAISS (GPU)")


if __name__ == "__main__":
    main()
