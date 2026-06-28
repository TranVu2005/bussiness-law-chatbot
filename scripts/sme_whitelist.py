"""
Dựng whitelist văn bản DN/SME cốt lõi + map content từ legacy/content (HF).

Vì sao: data/content (HF) rỗng ~11% gồm nhiều VB cốt lõi (123/2020 hóa đơn,
132/2018 & 200/2014 kế toán, 168/2025 & 01/2021 đăng ký DN...). legacy/content
(518k dòng, 0% rỗng) CÓ nội dung đầy đủ nhưng id-space KHÁC metadata -> phải
tra theo doc_code trích từ header "Số: ...".

Bước:
 1. Quét legacy/content -> map doc_code(chuẩn hoá) -> content dài nhất. Cache pickle.
 2. Lọc CHẶT metadata.parquet theo chủ đề DN/SME cốt lõi -> whitelist ứng viên.
 3. Xuất outputs/sme_whitelist.csv (cờ in_legacy / in_corpus) để DUYỆT trước khi build.

Chạy: python scripts/sme_whitelist.py
KHÔNG ghi corpus/index — chỉ phân tích + xuất CSV + cache.
"""
import csv
import os
import pickle
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

HF_DATASET = "th1nhng0/vietnamese-legal-documents"
CACHE = "scripts/.cache_legacy_bycode.pkl"
OUT_CSV = "outputs/sme_whitelist.csv"
CORPUS = "corpus/corpus/corpus_final.jsonl"

KEEP_STATUS = {"Còn hiệu lực", "Hết hiệu lực một phần"}
EXCLUDE_STATUS = {"Hết hiệu lực toàn bộ", "Ngưng hiệu lực",
                  "Ngưng hiệu lực một phần", "Không còn phù hợp"}
KEEP_TYPES = {"Luật", "Bộ luật", "Pháp lệnh", "Nghị định",
              "Thông tư", "Thông tư liên tịch"}
PRIMARY_TYPES = {"Luật", "Bộ luật", "Pháp lệnh"}
PROVINCIAL_RE = re.compile(r"H[ĐD]ND|UBND", re.I)

# Off-scope denylist (title) — loại VB rõ ràng ngoài DN/SME dù lọt keyword.
OFF_SCOPE = [
    "bí mật nhà nước", "thi hành án hình sự", "thi hành án dân sự", "tố tụng",
    "cảnh sát", "công an", "quốc phòng", "quân sự", "quân đội", "biên phòng",
    "dân quân", "sĩ quan", "cơ yếu", "điều ước quốc tế", "lãnh sự", "ngoại giao",
    "giám sát của quốc hội", "tổ chức tòa án", "viện kiểm sát", "trợ giúp pháp lý",
    "dân số", "giáo dục", "đào tạo", "y tế", "khám bệnh", "chữa bệnh", "dược",
    "giao thông", "đường bộ", "đường sắt", "hàng hải", "hàng không", "thủy sản",
    "nông nghiệp", "lâm nghiệp", "thú y", "môi trường", "khoáng sản", "tài nguyên",
    "di sản", "tôn giáo", "tín ngưỡng", "dân tộc", "thể thao", "du lịch", "văn hóa",
    "lăng chủ tịch", "dân chủ ở cơ sở", "công nghiệp quốc phòng", "phòng cháy",
    "thi đua", "khen thưởng", "đặc xá", "nuôi con nuôi", "hộ tịch", "quốc tịch",
    "bảo vệ bí mật", "an ninh", "vũ khí", "công nghiệp công nghệ số",
]

# Từ khoá CHẶT cho DN/SME cốt lõi (đã bỏ các từ rộng gây nhiễu:
# ngân hàng/tín dụng/tài chính/giá/phí/xây dựng/môi trường/xuất nhập khẩu/hải quan).
KEYWORDS = [
    "doanh nghiệp", "doanh nghiệp nhỏ và vừa", "hỗ trợ doanh nghiệp",
    "công ty", "hộ kinh doanh", "đăng ký doanh nghiệp", "đăng ký kinh doanh",
    "khởi nghiệp", "cổ phần", "góp vốn", "điều lệ",
    "đầu tư", "đấu thầu",
    "thuế", "hóa đơn", "kế toán", "kiểm toán",
    "lao động", "tiền lương", "bảo hiểm xã hội", "bảo hiểm thất nghiệp", "việc làm",
    "hợp đồng", "thương mại", "thương nhân", "cạnh tranh", "phá sản", "giải thể",
    "sở hữu trí tuệ", "nhãn hiệu", "sáng chế", "nhượng quyền",
    "chứng khoán", "trọng tài thương mại", "trọng tài", "người tiêu dùng",
    "giao dịch điện tử", "thương mại điện tử", "kinh doanh bảo hiểm",
    "dân sự", "vốn nhà nước",
]

# Ghim luật nền DN/SME hiện hành (force-include bất kể status — status không tin được).
# Dùng cho các luật bị đánh dấu hết hiệu lực SAI hoặc title không khớp keyword.
CURATED_KEEP = {
    "59/2020/QH14",   # Luật Doanh nghiệp
    "61/2020/QH14",   # Luật Đầu tư
    "04/2017/QH14",   # Luật Hỗ trợ DNNVV
    "39/2019/QH14",   # Luật Đầu tư công
    "22/2023/QH15",   # Luật Đấu thầu
    "38/2019/QH14",   # Luật Quản lý thuế
    "88/2015/QH13",   # Luật Kế toán
    "67/2011/QH12",   # Luật Kiểm toán độc lập
    "45/2019/QH14",   # Bộ luật Lao động
    "58/2014/QH13",   # Luật BHXH 2014
    "41/2024/QH15",   # Luật BHXH 2024
    "38/2013/QH13",   # Luật Việc làm
    "84/2015/QH13",   # Luật An toàn, vệ sinh lao động
    "91/2015/QH13",   # Bộ luật Dân sự
    "36/2005/QH11",   # Luật Thương mại
    "23/2018/QH14",   # Luật Cạnh tranh
    "51/2014/QH13",   # Luật Phá sản
    "50/2005/QH11",   # Luật Sở hữu trí tuệ
    "54/2019/QH14",   # Luật Chứng khoán
    "47/2010/QH12",   # Luật Các TCTD (cũ)
    "32/2024/QH15",   # Luật Các TCTD 2024
    "54/2010/QH12",   # Luật Trọng tài thương mại
    "20/2023/QH15",   # Luật Giao dịch điện tử
    "19/2023/QH15",   # Luật Bảo vệ quyền lợi người tiêu dùng
    "69/2014/QH13",   # Luật Quản lý, sử dụng vốn NN tại DN
    "08/2022/QH15",   # Luật Kinh doanh bảo hiểm
}


def norm_code(c):
    return re.sub(r"\s+", "", (c or "")).upper()


def build_legacy_map():
    if os.path.exists(CACHE):
        print(f"[legacy] dùng cache {CACHE}")
        return pickle.load(open(CACHE, "rb"))
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    print("[legacy] tải + quét legacy/content.parquet ...")
    p = hf_hub_download(HF_DATASET, "legacy/content.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    # Bắt SỐ HIỆU RIÊNG của VB: phải đứng ngay sau "Số:"/"Luật số:" (có dấu hai chấm)
    # -> tránh nhầm với mã VB được TRÍCH DẪN trong "Căn cứ Luật ... số 38/2019/QH14".
    #   N/YYYY/LOẠI  (59/2020/QH14, 123/2020/NĐ-CP, 64/2015/TTLT-BTC-BCT) | N/VBHN-CQ
    code_re = re.compile(
        r"(?i)\bsố\s*:\s*(\d{1,4}/(?:VBHN-[A-ZĐ0-9\-]+|(?:19|20)\d{2}/[A-ZĐ][A-Z0-9ĐĐ\-]*(?:/[A-ZĐ0-9\-]+)?))",
        re.UNICODE)
    best = {}        # code -> content
    best_score = {}  # code -> (n_dieu, length)  ưu tiên bản TIẾNG VIỆT (nhiều "Điều ")
    n = 0
    for b in pf.iter_batches(batch_size=8000, columns=["content"]):
        for c in b.to_pydict()["content"]:
            n += 1
            s = str(c)
            m = code_re.search(s[:500])   # mã VB nằm ở header đầu văn bản
            if not m:
                continue
            code = norm_code(m.group(1))
            # bản tiếng Anh có 0 "Điều " -> bị loại; tie-break theo độ dài
            score = (s.count("Điều "), len(s))
            if code not in best_score or score > best_score[code]:
                best_score[code] = score
                best[code] = s
    print(f"[legacy] {n} dòng -> {len(best)} doc_code distinct")
    pickle.dump(best, open(CACHE, "wb"))
    return best


def corpus_codes():
    import json
    codes = set()
    if os.path.exists(CORPUS):
        for line in open(CORPUS, encoding="utf-8"):
            line = line.strip()
            if line:
                codes.add(norm_code(json.loads(line).get("doc_code")))
    return codes


def title_matches(t):
    t = (t or "").lower()
    return any(k in t for k in KEYWORDS)


def title_offscope(t):
    t = (t or "").lower()
    return any(k in t for k in OFF_SCOPE)


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    legacy = build_legacy_map()
    incorpus = corpus_codes()

    print("[meta] tải + lọc metadata.parquet ...")
    mp = hf_hub_download(HF_DATASET, "data/metadata.parquet", repo_type="dataset")
    pf = pq.ParquetFile(mp)
    cols = ["id", "so_ky_hieu", "title", "loai_van_ban",
            "ngay_ban_hanh", "tinh_trang_hieu_luc", "co_quan_ban_hanh"]
    rows = []
    best_for_code = {}
    n = 0
    for b in pf.iter_batches(batch_size=4000, columns=cols):
        for r in b.to_pylist():
            n += 1
            loai = (r.get("loai_van_ban") or "").strip()
            if loai not in KEEP_TYPES:
                continue
            so = (r.get("so_ky_hieu") or "").strip()
            status = (r.get("tinh_trang_hieu_luc") or "").strip()
            is_vbhn = "VBHN" in so.upper()
            nc = norm_code(so)
            is_curated = nc in CURATED_KEEP
            coq = r.get("co_quan_ban_hanh") or ""
            if PROVINCIAL_RE.search(so) or "nhân dân" in coq.lower():
                continue
            title = (r.get("title") or "").strip()
            # Lọc chủ đề cho MỌI loại (kể cả Luật) + bỏ off-scope rõ ràng
            # (luật nền CURATED bỏ qua lọc chủ đề: title đôi khi chỉ là "Dân sự").
            if not is_curated and (not title_matches(title) or title_offscope(title)):
                continue
            issued = r.get("ngay_ban_hanh") or ""
            ym = re.search(r"(\d{4})", issued)
            year = int(ym.group(1)) if ym else 0
            if year and year < 2005 and not is_curated:
                continue
            # ── Hiệu lực (status KHÔNG đáng tin → loại + rescue) ──────────────
            # Loại trạng thái hết/ngưng hiệu lực, NHƯNG: (a) luật nền CURATED giữ
            # vô điều kiện; (b) rescue Luật/Bộ luật/Pháp lệnh >=2015 đúng chủ đề.
            rescued = False
            if is_curated:
                rescued = status in EXCLUDE_STATUS  # ghim, đánh dấu nếu status xấu
            elif status in EXCLUDE_STATUS:
                if loai in PRIMARY_TYPES and year >= 2015:
                    rescued = True   # giữ lại — gần như chắc là metadata sai
                else:
                    continue
            elif status not in KEEP_STATUS and not (is_vbhn or status == ""):
                # trạng thái lạ/khác → bỏ cho an toàn (trừ VBHN/rỗng)
                continue
            # dedup theo so_ky_hieu: ưu tiên dòng CÒN hiệu lực, rồi bản mới nhất.
            srank = 2 if status == "Còn hiệu lực" else (1 if status in KEEP_STATUS or is_vbhn else 0)
            key = (srank, year, n)
            if nc in best_for_code and best_for_code[nc][0] >= key:
                continue
            best_for_code[nc] = (key, {
                "doc_code": so, "doc_type": loai, "status": status,
                "year": year, "title": title, "rescued": int(rescued),
            })
    cand = [v[1] for v in best_for_code.values()]
    print(f"[meta] quét {n:,} -> whitelist ứng viên {len(cand):,} VB (sau dedup)")

    os.makedirs("outputs", exist_ok=True)
    n_leg = n_cur = n_both = n_none = 0
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_code", "doc_type", "status", "rescued", "year",
                    "in_legacy", "legacy_len", "in_corpus", "title"])
        for c in sorted(cand, key=lambda x: (-x["year"], x["doc_code"])):
            nc = norm_code(c["doc_code"])
            inleg = nc in legacy
            inc = nc in incorpus
            n_leg += inleg
            n_cur += inc
            n_both += inleg and inc
            n_none += (not inleg) and (not inc)
            w.writerow([c["doc_code"], c["doc_type"], c["status"], c["rescued"],
                        c["year"], int(inleg), len(legacy[nc]) if inleg else 0,
                        int(inc), c["title"]])
    n_resc = sum(c["rescued"] for c in cand)
    print(f"\n=== WHITELIST {len(cand):,} VB ===")
    print(f"  rescue (luật nền bị đánh dấu hết hiệu lực sai): {n_resc:,}")
    print(f"  có trong legacy (vá được content): {n_leg:,}")
    print(f"  đã có trong corpus hiện tại:        {n_cur:,}")
    print(f"  KHÔNG legacy & KHÔNG corpus:        {n_none:,} (sẽ thiếu)")
    print(f"\nDanh sách -> {OUT_CSV} (duyệt trước khi build)")


if __name__ == "__main__":
    main()
