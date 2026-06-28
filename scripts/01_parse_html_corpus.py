"""
Parse tất cả HTML files trong corpus/raw/html/ thành corpus_final.jsonl
với multi-granularity chunking: Điều → Khoản → Điểm + Sliding window.

Chạy: python scripts/01_parse_html_corpus.py
Kết quả: corpus/corpus/corpus_final.jsonl
"""
import io
import json
import re
import sys
from pathlib import Path
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from bs4 import BeautifulSoup, NavigableString
from tqdm import tqdm

HTML_DIR = Path("corpus/raw/html")
META_DIR = Path("corpus/raw/metadata")
OUTPUT_PATH = Path("corpus/corpus/corpus_final.jsonl")

# Ngưỡng để tạo sub-chunks
MIN_KHOAN_TEXT = 30       # chars tối thiểu cho 1 khoản
MIN_DIEM_TEXT = 40        # chars tối thiểu cho 1 điểm
MIN_WINDOW_CONTENT = 500  # chars tối thiểu để áp dụng sliding window
WINDOW_SIZE = 700         # chars mỗi window (≈ 120-175 tokens)
WINDOW_STRIDE = 500       # stride (giảm overlap còn ~30% để bớt trùng lặp)

# Văn bản đã xác minh phải loại (hết hiệu lực bị thay / trùng do crawl).
# Khớp theo doc_code đã chuẩn hoá; thêm 2 mẫu mã rác bằng substring.
REMOVE_DOC_CODES = {
    "95/2013/NĐ-CP", "28/2020/NĐ-CP",          # chế tài lao động cũ → 12/2022 thay
    "19/2012/QhH13",                            # lỗi gõ mã → giữ 19/2012/QH13
    "08/2007/TTLT-NHNN_BCA-BTP",               # mã lỗi gạch dưới
}

# Văn bản ngoài phạm vi DN/SME đã lọc (DROP+REVIEW), do scripts/scope_apply.py sinh ra.
# Nạp để re-parse giữ nguyên phạm vi. Tạo/cập nhật danh sách bằng scope_classify + scope_apply.
_SCOPE_DROP_PATH = Path("data/scope_dropped_codes.json")
SCOPE_DROP_CODES = set(
    json.loads(_SCOPE_DROP_PATH.read_text(encoding="utf-8"))
) if _SCOPE_DROP_PATH.exists() else set()

def is_removed_doc(doc_code: str) -> bool:
    c = (doc_code or "").lstrip("'").strip()
    if c in REMOVE_DOC_CODES or c in SCOPE_DROP_CODES:
        return True
    low = c.lower()
    return "trùng" in low or "kiên ttcp" in low   # "VĂN BẢN TRÙNG", "07 /2017/TT-BCT kiên ttcp"


# ─── Text utilities ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"&#\d+;", "", text)
    return text.strip()


def load_metadata(doc_id: str) -> dict:
    meta_path = META_DIR / f"{doc_id}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


# ─── Sub-chunk splitters ───────────────────────────────────────────────────────

# Thứ tự chữ cái điểm theo văn bản pháp luật VN (có đ, bỏ f, dùng g thay vì f).
_DIEM_ORDER = "a b c d đ e g h i k l m n o p q r s t u v x y".split()


def _preceded_by_ref(text: str, pos: int, span: int = 9) -> bool:
    """Marker đứng sau 'Điều/khoản/điểm' là THAM CHIẾU, không phải ranh giới."""
    ctx = text[max(0, pos - span):pos].lower()
    return ("điều" in ctx) or ("khoản" in ctx) or ("điểm" in ctx)


def split_into_khoan(content: str) -> list[tuple[str, str]]:
    """Tách khoản theo marker INLINE 'N. ' (content thường mất newline sau clean_text).
    Chỉ nhận dãy tăng dần 1,2,3... để tránh dính 'Điều 17.'/'khoản 2.' và số lạc.
    Returns [(khoan_num, khoan_text), ...]."""
    cands = [(m.start(), int(m.group(1)))
             for m in re.finditer(r"(?:(?<=\s)|^)(\d{1,2})\.\s", content)]
    bounds: list[tuple[int, str]] = []
    expected = 1
    for pos, num in cands:
        if num == expected and not _preceded_by_ref(content, pos):
            bounds.append((pos, str(num)))
            expected += 1
    if len(bounds) < 2:
        return []

    result = []
    for idx, (pos, knum) in enumerate(bounds):
        end = bounds[idx + 1][0] if idx + 1 < len(bounds) else len(content)
        text = content[pos:end].strip()
        if len(text) >= MIN_KHOAN_TEXT:
            result.append((knum, text))
    return result


def split_into_diem(text: str) -> list[tuple[str, str]]:
    """Tách điểm theo marker INLINE 'x) ', dãy theo thứ tự chữ cái VN a,b,c,d,đ,e,g...
    Returns [(diem_label, diem_text), ...]."""
    cands = [(m.start(), m.group(1))
             for m in re.finditer(r"(?:(?<=\s)|^)([a-zđ])\)\s", text)]
    bounds: list[tuple[int, str]] = []
    ei = 0
    for pos, lab in cands:
        if ei < len(_DIEM_ORDER) and lab == _DIEM_ORDER[ei] and not _preceded_by_ref(text, pos):
            bounds.append((pos, lab))
            ei += 1
    if len(bounds) < 2:
        return []

    result = []
    for idx, (pos, dlabel) in enumerate(bounds):
        end = bounds[idx + 1][0] if idx + 1 < len(bounds) else len(text)
        dtext = text[pos:end].strip()
        if len(dtext) >= MIN_DIEM_TEXT:
            result.append((dlabel, dtext))
    return result


def sliding_windows(content: str) -> list[tuple[int, str]]:
    """Tạo sliding window chunks từ nội dung dài."""
    if len(content) <= WINDOW_SIZE:
        return []
    chunks = []
    i, idx = 0, 0
    while i < len(content):
        chunk = content[i : i + WINDOW_SIZE]
        if len(chunk) >= 100:
            chunks.append((idx, chunk))
        i += WINDOW_STRIDE
        idx += 1
    return chunks


# ─── Embedding text builders ───────────────────────────────────────────────────

def _build_embedding_text(doc: dict, meta: dict) -> str:
    parts = [f"Văn bản: {doc['doc_name']} {doc['doc_code']}"]
    if meta.get("doc_type"):
        parts.append(f"Loại: {meta['doc_type']}")
    if meta.get("domain"):
        parts.append(f"Lĩnh vực: {meta['domain']}")
    if meta.get("status"):
        parts.append(f"Tình trạng: {meta['status']}")
    title_line = f"{doc['article']}. {doc['article_title']}" if doc.get("article_title") else doc["article"]
    parts.append(title_line)
    parts.append(doc["content"][:1200])
    return "\n".join(parts)


def _build_sub_embedding_text(doc: dict, meta: dict) -> str:
    parts = [f"Văn bản: {doc['doc_name']} {doc['doc_code']}"]
    if meta.get("doc_type"):
        parts.append(f"Loại: {meta['doc_type']}")
    if meta.get("domain"):
        parts.append(f"Lĩnh vực: {meta['domain']}")
    title_line = f"{doc['article']}. {doc['article_title']}" if doc.get("article_title") else doc["article"]

    chunk_type = doc.get("chunk_type", "dieu")
    if chunk_type == "khoan":
        parts.append(f"{title_line} — Khoản {doc['khoan_number']}")
    elif chunk_type == "diem":
        parts.append(f"{title_line} — Khoản {doc['khoan_number']} Điểm {doc['diem_label']}")
    elif chunk_type == "window":
        parts.append(f"{title_line} [đoạn {doc['window_index'] + 1}]")
    else:
        parts.append(title_line)

    parts.append(doc["content"][:1000])
    return "\n".join(parts)


# ─── Chunk factory ─────────────────────────────────────────────────────────────

def _make_article(art_id, doc_code, doc_name, article, article_num,
                  article_title, content, meta) -> dict:
    doc = {
        "id": art_id,
        "dieu_id": art_id,   # điều-level ID dùng cho output competition
        "doc_code": doc_code,
        "doc_name": doc_name,
        "article": article,
        "article_number": article_num,
        "article_title": article_title,
        "content": content,
        "chunk_type": "dieu",
    }
    doc["text_for_embedding"] = _build_embedding_text(doc, meta)
    return doc


def _make_khoan_chunk(article: dict, khoan_num: str, khoan_text: str,
                      meta: dict) -> dict:
    chunk_id = f"{article['id']}|Khoản {khoan_num}"
    doc = {
        "id": chunk_id,
        "dieu_id": article["id"],
        "doc_code": article["doc_code"],
        "doc_name": article["doc_name"],
        "article": article["article"],
        "article_number": article["article_number"],
        "article_title": article["article_title"],
        "khoan_number": khoan_num,
        "content": khoan_text,
        "chunk_type": "khoan",
        "parent_id": article["id"],
    }
    doc["text_for_embedding"] = _build_sub_embedding_text(doc, meta)
    return doc


def _make_diem_chunk(parent: dict, diem_label: str, diem_text: str,
                     meta: dict) -> dict:
    chunk_id = f"{parent['id']}|Điểm {diem_label}"
    doc = {
        "id": chunk_id,
        "dieu_id": parent.get("dieu_id", parent["id"]),
        "doc_code": parent["doc_code"],
        "doc_name": parent["doc_name"],
        "article": parent["article"],
        "article_number": parent["article_number"],
        "article_title": parent["article_title"],
        "khoan_number": parent.get("khoan_number", ""),
        "diem_label": diem_label,
        "content": diem_text,
        "chunk_type": "diem",
        "parent_id": parent["id"],
    }
    doc["text_for_embedding"] = _build_sub_embedding_text(doc, meta)
    return doc


def _make_window_chunk(article: dict, win_idx: int, win_text: str,
                       meta: dict) -> dict:
    chunk_id = f"{article['id']}|w{win_idx}"
    doc = {
        "id": chunk_id,
        "dieu_id": article["id"],
        "doc_code": article["doc_code"],
        "doc_name": article["doc_name"],
        "article": article["article"],
        "article_number": article["article_number"],
        "article_title": article["article_title"],
        "window_index": win_idx,
        "content": win_text,
        "chunk_type": "window",
        "parent_id": article["id"],
    }
    doc["text_for_embedding"] = _build_sub_embedding_text(doc, meta)
    return doc


# ─── Expansion logic ───────────────────────────────────────────────────────────

def expand_article(article: dict, meta: dict) -> list[dict]:
    """
    Từ 1 Điều, sinh ra các Khoản + Điểm + Sliding window chunks.
    Không bao gồm bản thân điều (đã được xử lý riêng).
    """
    sub_chunks: list[dict] = []
    content = article["content"]

    khoan_list = split_into_khoan(content)

    if len(khoan_list) >= 2:
        # Điều CÓ cấu trúc: khoản (+ điểm) đã phủ hết nội dung theo ranh giới ngữ
        # nghĩa → KHÔNG tạo window (window chỉ là fallback, trước đây gây phình 67%).
        for khoan_num, khoan_text in khoan_list:
            kchunk = _make_khoan_chunk(article, khoan_num, khoan_text, meta)
            sub_chunks.append(kchunk)

            diem_list = split_into_diem(khoan_text)
            for diem_label, diem_text in diem_list:
                sub_chunks.append(_make_diem_chunk(kchunk, diem_label, diem_text, meta))

    else:
        # Thử tìm điểm trực tiếp trong điều (không qua khoản)
        diem_list = split_into_diem(content)
        for diem_label, diem_text in diem_list:
            sub_chunks.append(_make_diem_chunk(article, diem_label, diem_text, meta))

        # Sliding window CHỈ cho điều dài KHÔNG có cấu trúc khoản/điểm (fallback thật)
        if len(content) >= MIN_WINDOW_CONTENT and not diem_list:
            for win_idx, win_text in sliding_windows(content):
                sub_chunks.append(_make_window_chunk(article, win_idx, win_text, meta))

    return sub_chunks


# ─── HTML parsers ──────────────────────────────────────────────────────────────

def parse_html_file(html_path: Path) -> list[dict]:
    doc_id = html_path.stem
    meta = load_metadata(doc_id)

    doc_code = meta.get("doc_code", "")
    doc_name = meta.get("doc_name", "")
    if not doc_code or not doc_name:
        doc_code = doc_id.replace("-", "/", 2).replace("-", " ", 1)
        doc_name = f"Văn bản {doc_code}"

    if is_removed_doc(doc_code):   # văn bản hết hiệu lực bị thay / trùng do crawl
        return []

    html = html_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    dieu_anchors = soup.find_all("a", attrs={"name": re.compile(r"^dieu_\d+[a-z]?$", re.I)})

    if dieu_anchors:
        articles = _extract_by_anchor(soup, dieu_anchors, doc_code, doc_name, meta)
    else:
        articles = _extract_by_text_pattern(soup, doc_code, doc_name, meta)

    # Expand mỗi điều thành sub-chunks
    all_chunks: list[dict] = []
    for art in articles:
        all_chunks.append(art)
        all_chunks.extend(expand_article(art, meta))

    return all_chunks


def _extract_by_anchor(soup, anchors, doc_code, doc_name, meta) -> list[dict]:
    articles = []
    for idx, anchor in enumerate(anchors):
        name_val = anchor.get("name", "")
        num_match = re.search(r"(\d+[a-z]?)", name_val, re.I)
        if not num_match:
            continue
        article_num = num_match.group(1)
        article_str = f"Điều {article_num}"

        parent = anchor.parent
        header_text = clean_text(parent.get_text(" "))

        title_match = re.search(rf"Điều\s+{re.escape(article_num)}\.?\s*(.{{0,150}})", header_text)
        article_title = title_match.group(1).strip() if title_match else ""
        if len(article_title) > 120:
            article_title = article_title[:120]

        content_parts = [header_text]
        next_anchor = anchors[idx + 1] if idx + 1 < len(anchors) else None

        for sibling in parent.next_siblings:
            if isinstance(sibling, NavigableString):
                t = sibling.strip()
                if t:
                    content_parts.append(t)
                continue
            if next_anchor and sibling.find("a", attrs={"name": next_anchor.get("name")}):
                break
            t = clean_text(sibling.get_text(" "))
            if t:
                content_parts.append(t)
            if sum(len(p) for p in content_parts) > 4000:
                break

        content = "\n".join(p for p in content_parts if p)[:4000]
        if len(content.strip()) < 20:
            continue

        art_id = f"{doc_code}|{doc_name}|{article_str}"
        articles.append(_make_article(
            art_id, doc_code, doc_name, article_str, article_num,
            article_title, content, meta,
        ))
    return articles


# Từ nối đứng ngay sau "Điều N" ⇒ là THAM CHIẾU CHÉO ("Điều 18 của Bộ luật...",
# "Điều 5 tại...", "Điều 9 này"), KHÔNG phải tiêu đề điều ⇒ bỏ.
_REF_AFTER_DIEU = re.compile(
    r"^(của|tại|theo|này|nêu|được|số|khoản|điểm|và|hoặc|trên|dưới|sau|trước|cùng|nói|đó|ấy)\b",
    re.IGNORECASE,
)


def _find_dieu_headings(full_text, strict=True):
    """Trả về [(pos, article_num, title_text), ...].
    strict=True: chỉ nhận 'Điều N' ở đầu dòng và không phải tham chiếu chéo."""
    out = []
    if strict:
        rx = re.compile(r"(?m)^[\s\W]*Điều\s+(\d+[a-z]?)\s*([.:])?\s*([^\n]*)")
        for m in rx.finditer(full_text):
            num, punct, rest = m.group(1), m.group(2), (m.group(3) or "").strip()
            # không có dấu '.'/':' sau số VÀ phần sau bắt đầu bằng từ nối ⇒ tham chiếu
            if not punct and _REF_AFTER_DIEU.match(rest):
                continue
            # nội dung bắt đầu từ "Điều" (bỏ phần [\s\W]* dẫn đầu)
            pos = m.start() + (m.group(0).find("Điều"))
            out.append((pos, num, rest[:120]))
    else:  # fallback lỏng (hành vi cũ) nếu strict tìm được quá ít
        rx = re.compile(r"(Điều\s+(\d+[a-z]?)\.?\s*)([^\n]*\n)", re.MULTILINE | re.UNICODE)
        for m in rx.finditer(full_text):
            out.append((m.start(), m.group(2), clean_text(m.group(3))[:120]))
    return out


def _extract_by_text_pattern(soup, doc_code, doc_name, meta) -> list[dict]:
    full_text = soup.get_text("\n")
    heads = _find_dieu_headings(full_text, strict=True)
    # an toàn: chỉ quay lại lỏng khi strict gần như RỖNG (định dạng heading lạ,
    # không ở đầu dòng). KHÔNG so tỉ lệ với loose vì loose bị thổi phồng bởi tham chiếu chéo.
    if len(heads) < 2:
        heads = _find_dieu_headings(full_text, strict=False)

    articles = []
    for idx, (start, article_num, title) in enumerate(heads):
        article_str = f"Điều {article_num}"
        end = heads[idx + 1][0] if idx + 1 < len(heads) else min(start + 4000, len(full_text))
        content = clean_text(full_text[start:end])[:4000]
        if len(content) < 20:
            continue
        art_id = f"{doc_code}|{doc_name}|{article_str}"
        articles.append(_make_article(
            art_id, doc_code, doc_name, article_str, article_num,
            clean_text(title)[:120], content, meta,
        ))
    return articles


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    html_files = sorted(HTML_DIR.glob("*.html"))
    print(f"Found {len(html_files)} HTML files")

    all_chunks: list[dict] = []
    seen_ids: set[str] = set()

    for html_path in tqdm(html_files, desc="Parsing HTML"):
        try:
            chunks = parse_html_file(html_path)
            for c in chunks:
                if c["id"] not in seen_ids:
                    seen_ids.add(c["id"])
                    all_chunks.append(c)
        except Exception as e:
            print(f"  ERROR {html_path.name}: {e}")

    # Stats
    type_counts = Counter(c["chunk_type"] for c in all_chunks)
    print(f"\n=== Parse results ===")
    for chunk_type, count in sorted(type_counts.items()):
        print(f"  {chunk_type:8s}: {count:,}")
    print(f"  {'TOTAL':8s}: {len(all_chunks):,}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nCorpus saved → {OUTPUT_PATH}")
    print(f"Đạt tiêu chí 20k: {'✓ OK' if len(all_chunks) >= 20000 else f'✗ CHƯA ({len(all_chunks):,}/20,000)'}")


if __name__ == "__main__":
    main()
