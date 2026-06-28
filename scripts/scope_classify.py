"""
Phân loại văn bản theo phạm vi DN/SME (Thận trọng + Lai ghép-bằng chứng).

Bước 1: gán DROP/KEEP/REVIEW theo doc_name + domain (guard in-scope thắng).
Bước 2: lưới an toàn — BM25 retrieve 2000 câu, đếm q_freq; DROP có q_freq>=THRESH → REVIEW.
Bước 3: xuất outputs/corpus_scope_review.csv để người dùng duyệt.

Chạy: python scripts/scope_classify.py
KHÔNG xóa gì — chỉ phân tích + xuất CSV.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

CORPUS = "corpus/corpus/corpus_final.jsonl"
META_GLOB = "corpus/raw/metadata/*.json"
QUESTIONS = "datasets/R2AIStage1DATA.json"
OUT_CSV = "outputs/corpus_scope_review.csv"

EVIDENCE_TOPK = 50      # top-K chunk/câu khi BM25
EVIDENCE_THRESH = 3     # DROP candidate có q_freq >= ngưỡng này → hạ về REVIEW

# ─── Từ khóa phân loại (so khớp trên doc_name + domain, đã lower) ────────────────

IN_SCOPE = [
    "doanh nghiệp", "công ty", "cổ đông", "vốn điều lệ", "vốn góp", "thuế", "phí",
    "lệ phí", "hóa đơn", "lao động", "tiền lương", "tiền công", "bảo hiểm xã hội",
    "bảo hiểm thất nghiệp", "việc làm", "hợp đồng", "thương mại", "đầu tư", "đấu thầu",
    "ngân hàng", "tín dụng", "tiền tệ", "ngoại hối", "chứng khoán", "trái phiếu",
    "tài chính", "kế toán", "kiểm toán", "xuất khẩu", "nhập khẩu", "hải quan",
    "sở hữu trí tuệ", "nhãn hiệu", "sáng chế", "cạnh tranh", "hợp tác xã", "phá sản",
    "trọng tài thương mại", "giải thể", "dân sự", "kinh doanh", "ngân sách",
    # bổ sung: nền tảng/in-scope rõ bị rơi nhầm vùng xám
    "ngoại thương", "người tiêu dùng", "xây dựng", "nhà ở", "bất động sản",
    "xử lý vi phạm hành chính", "kinh tế", "điện lực", "viễn thông", "tài sản công",
]

OUT_SCOPE = [
    "hình sự", "tố tụng hình sự", "thi hành án hình sự", "tư pháp người chưa thành niên",
    "hàng hải", "tàu biển", "hàng không", "thủy sản", "kiểm ngư",
    "nông nghiệp", "trồng trọt", "chăn nuôi", "thú y", "lâm nghiệp", "bảo vệ thực vật",
    "di sản văn hóa", "văn hóa", "thể thao", "du lịch", "thể dục",
    "y tế", "khám chữa bệnh", "khám bệnh", "chữa bệnh", "dược", "hiv", "dịch bệnh",
    "giáo dục", "đào tạo", "dạy nghề", "giáo dục nghề nghiệp",
    "quốc phòng", "công an", "biên phòng", "dân quân", "cảnh sát biển", "sĩ quan",
    "cơ yếu", "quân sự", "phòng thủ dân sự", "quân y", "động viên",
    "giao thông", "đường bộ", "đường sắt", "đường thủy", "đường biển",
    "môi trường", "tài nguyên", "khoáng sản", "địa chất", "khí hậu", "thủy văn",
    "thủy lợi", "đê điều",
    "ngoại giao", "điều ước quốc tế", "lãnh sự", "dân tộc", "tôn giáo", "tín ngưỡng",
    "di sản", "lý lịch tư pháp", "đặc xá", "nuôi con nuôi", "hộ tịch", "quốc tịch",
    "bồi thường nhà nước", "mặt trận tổ quốc", "thi đua", "khen thưởng",
    "kiểm dịch thực vật", "vũ khí", "phòng cháy", "chữa cháy",
    "tố tụng hành chính", "tổ chức tòa án", "viện kiểm sát", "giám sát của quốc hội",
]

# Domain rõ ràng ngoài phạm vi (so khớp trên domain riêng, chính xác hơn tên)
OUT_DOMAINS = OUT_SCOPE  # dùng chung từ khóa, kiểm tra cả domain lẫn name


def norm_code(c):
    return (c or "").lstrip("'").strip()


def classify(name, domain):
    text = f"{name} {domain}".lower()
    in_hit = next((k for k in IN_SCOPE if k in text), None)
    if in_hit:
        return "KEEP", f"in:{in_hit}"
    out_hit = next((k for k in OUT_SCOPE if k in text), None)
    if out_hit:
        return "DROP", f"out:{out_hit}"
    return "REVIEW", "khong-khop"


def main():
    metas = {}
    for fp in glob.glob(META_GLOB):
        d = json.load(open(fp, encoding="utf-8"))
        metas[norm_code(d.get("doc_code"))] = d

    chunks = Counter()
    name_in_corpus = {}
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            code = norm_code(c.get("doc_code"))
            chunks[code] += 1
            name_in_corpus.setdefault(code, c.get("doc_name", ""))

    docs = sorted(chunks)
    decision = {}
    rule = {}
    for code in docs:
        m = metas.get(code, {})
        name = m.get("doc_name") or name_in_corpus.get(code, "")
        domain = m.get("domain") or ""
        decision[code], rule[code] = classify(name, domain)

    # ─── Bước 2: BM25 evidence ───────────────────────────────────────────────
    print("Bước 2: BM25 retrieve 2000 câu để đếm q_freq (vài phút)...")
    from src.retrieval.bm25_retriever import BM25Retriever
    bm = BM25Retriever()
    questions = json.load(open(QUESTIONS, encoding="utf-8"))
    q_freq = Counter()
    for i, q in enumerate(questions):
        res = bm.search(q["question"], top_k=EVIDENCE_TOPK)
        seen = set()
        for r in res:
            code = norm_code(r["doc"].get("doc_code"))
            if code not in seen:
                seen.add(code)
                q_freq[code] += 1
        if (i + 1) % 500 == 0:
            print(f"   {i+1}/{len(questions)}")

    # LƯU Ý: KHÔNG dùng q_freq để "rescue" DROP nữa — BM25 over-retrieve văn bản LỚN
    # (nhiều chunk, từ phổ thông) nên q_freq thiên lệch, bảo vệ nhầm đúng VB cần bỏ.
    # q_freq chỉ giữ làm THÔNG TIN trong CSV để người dùng tham khảo khi duyệt.
    downgraded = 0

    # ─── Bước 3: xuất CSV + thống kê ─────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    order = {"DROP": 0, "REVIEW": 1, "KEEP": 2}
    rows = sorted(docs, key=lambda c: (order[decision[c]], -chunks[c]))
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_code", "doc_type", "domain", "status", "chunks",
                    "q_freq", "decision", "matched_rule", "doc_name"])
        for code in rows:
            m = metas.get(code, {})
            w.writerow([code, m.get("doc_type", ""), m.get("domain", ""),
                        m.get("status", ""), chunks[code], q_freq[code],
                        decision[code], rule[code],
                        m.get("doc_name") or name_in_corpus.get(code, "")])

    cnt = Counter(decision.values())
    drop_chunks = sum(chunks[c] for c in docs if decision[c] == "DROP")
    print("\n=== KẾT QUẢ PHÂN LOẠI ===")
    for k in ("DROP", "REVIEW", "KEEP"):
        n = cnt.get(k, 0)
        ch = sum(chunks[c] for c in docs if decision[c] == k)
        print(f"  {k:7s}: {n:5d} VB | {ch:7d} chunk")
    print(f"  (DROP→REVIEW do evidence: {downgraded})")
    print(f"\n  Corpus sau khi xóa DROP: {sum(chunks.values()) - drop_chunks:,} / {sum(chunks.values()):,} chunk")
    print(f"\n--- 25 VB DROP lớn nhất ---")
    for code in [c for c in rows if decision[c] == "DROP"][:25]:
        m = metas.get(code, {})
        print(f"  {code:16s} {chunks[code]:5d}ch q={q_freq[code]:<3d} [{rule[code]:14s}] {(m.get('doc_name') or '')[:50]}")
    print(f"\nDanh sách đầy đủ → {OUT_CSV} (duyệt trước khi xóa)")


if __name__ == "__main__":
    main()
