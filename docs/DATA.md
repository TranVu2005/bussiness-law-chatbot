# Tài liệu mô tả dữ liệu

## 1. Nguồn dữ liệu

Corpus được **đội tự thu thập** từ các nguồn văn bản pháp luật chính thức của Việt Nam:

| Nguồn | Vai trò |
|---|---|
| [vbpl.vn](https://vbpl.vn) — Cơ sở dữ liệu quốc gia về VBQPPL | Văn bản gốc (crawl) |
| [thuvienphapluat.vn](https://thuvienphapluat.vn) | Bổ sung văn bản, đối chiếu |
| HuggingFace `th1nhng0/vietnamese-legal-documents` (config `legacy/content`) | Vá nội dung điều luật còn thiếu/rỗng |

Phạm vi: tập trung **pháp luật doanh nghiệp / SME** (Luật Doanh nghiệp, Đầu tư, Lao động,
hóa đơn, kế toán, đăng ký kinh doanh, hỗ trợ DNNVV, thuế liên quan...). Các văn bản ngoài
phạm vi (hình sự, tố tụng, quốc phòng, thi hành án...) đã được lọc bỏ (xem
`scripts/scope_classify.py`, `scripts/sme_whitelist.py`; danh sách loại tại
`data/scope_dropped_codes.json`).

## 2. Quy trình tạo dữ liệu (tái hiện)

```
crawl_vbpl.py / download_hf_corpus.py   →  raw HTML / HF content
        │
01_parse_html_corpus.py                 →  tách Chương→Điều→Khoản→Điểm, chunk theo Điều
        │
sme_whitelist.py / scope_classify.py    →  lọc phạm vi DN/SME
        │
build_sme_corpus.py                     →  corpus/corpus/corpus_final.jsonl
        │
08_build_index.py                       →  data/bm25.pkl + data/faiss.index (+ embedding_config.json)
        │
11_migrate_to_qdrant.py                 →  Qdrant collection + data/bm25_vocab.json (cho serving)
```

## 3. Cấu trúc & định dạng

**`corpus/corpus/corpus_final.jsonl`** — mỗi dòng là một JSON (một chunk = một đơn vị truy hồi):

| Trường | Kiểu | Mô tả |
|---|---|---|
| `id` | string | Định danh chunk, dạng `<doc_code>\|<doc_name>\|Điều X` (có thể kèm hậu tố chunk) |
| `dieu_id` | string | Định danh **cấp Điều** `<doc_code>\|<doc_name>\|Điều X` (dùng gộp article-level) |
| `doc_code` | string | Mã văn bản, vd `04/2017/QH14` |
| `doc_name` | string | Tên đầy đủ: *Loại văn bản + mã + tiêu đề tóm tắt* |
| `article` | string | Nhãn điều, vd `Điều 4` |
| `article_number` | string | Số điều, vd `4` |
| `article_title` | string | Tiêu đề điều (nếu có) |
| `content` | string | Nội dung điều/khoản |
| `chunk_type` | string | `dieu` \| `khoan` \| `diem` \| `window` |
| `text_for_embedding` | string | Văn bản đã chuẩn hoá để encode embedding |

**Thống kê:** **248.215 chunk** / **1.808 văn bản**.

Quy ước chấm điểm: hệ thống trích mẫu `Điều X` từ cả `answer` lẫn `relevant_articles`;
định danh đầy đủ `code|name|Điều X` được chuẩn hoá về `Điều X` khi so khớp.

**Các file dữ liệu khác (trong bundle):**

| File | Mô tả |
|---|---|
| `datasets/R2AIStage1DATA.json` | Input thi: 2.000 câu hỏi (`id`, `question`) |
| `corpus/corpus/synthetic_qa.json` | Cặp câu hỏi–điều luật sinh tự động (đo Recall) |
| `corpus/corpus/crossdoc_eval.json` | Tập eval câu hỏi đa văn bản (nhiều gold/câu) |
| `data/faiss.index` | FAISS `IndexFlatIP`, 248.215 vector 1024-d (đã chuẩn hoá) |
| `data/bm25.pkl` | `BM25Okapi` (k1=1.5, b=0.75) trên cùng corpus |
| `data/bm25_vocab.json` | Ánh xạ term→id cho sparse query trên Qdrant |
| `data/embedding_config.json` | `{model_name, is_e5, dim}` của embedding |

## 4. Hướng dẫn truy cập / sử dụng

Dữ liệu chia sẻ qua Google Drive (quá lớn để đưa vào source):

> **Link tải `r2ai-data-bundle.zip`:** `<<https://drive.google.com/file/d/1ep2Ep1dUMfZdfzkxKlGfCwAVFeghMwBP/view?usp=drive_link>>`

Giải nén vào **gốc dự án**, giữ nguyên cấu trúc bên trong zip:

```bash
unzip r2ai-data-bundle.zip -d /đường/dẫn/bussiness-law-chatbot/
```

Sau giải nén, `data/`, `corpus/corpus/`, `datasets/` sẽ có đủ file để chạy lại (xem
[README.md](../README.md) mục 6). Đọc trực tiếp một dòng để kiểm tra:

```bash
head -n 1 corpus/corpus/corpus_final.jsonl | python -m json.tool
```
