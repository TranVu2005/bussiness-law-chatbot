# Trợ lý Pháp luật Doanh nghiệp Việt Nam (R2AI Legal Chatbot)

Hệ thống **RAG (Retrieval-Augmented Generation)** trả lời câu hỏi pháp luật doanh nghiệp /
SME tiếng Việt: truy hồi đúng các **Điều luật** liên quan và sinh câu trả lời có **trích dẫn
"Điều X, <văn bản>"**, hạn chế tối đa bịa đặt (hallucination).

Sản phẩm gồm 2 hình thái dùng chung một lõi xử lý:
- **Pipeline batch** (thi đấu): chạy 2.000 câu → `results.json` (Precision/Recall/F2).
- **Chatbot demo (production)**: Web UI + API streaming + Vector DB (Qdrant) + Guardrails, đóng gói Docker.

> **Dữ liệu & index KHÔNG nằm trong repo** (quá lớn) — tải qua link Drive ở [mục 5](#5-tải-dữ-liệu--checkpoint).
> Chi tiết: [docs/DATA.md](docs/DATA.md) (dữ liệu) và [docs/MODEL.md](docs/MODEL.md) (mô hình/checkpoint).

---

## 1. Tổng quan bài toán

| Hạng mục | Nội dung |
|---|---|
| Lĩnh vực | Pháp luật doanh nghiệp / SME Việt Nam — Legal IR & QA |
| Đầu vào | Câu hỏi pháp lý tiếng Việt (`datasets/R2AIStage1DATA.json`, 2.000 câu) |
| Đầu ra | `results.json`: `answer` + `relevant_docs` + `relevant_articles` |
| Task 1 — Retrieval | Tìm **tập** điều luật liên quan (set retrieval) |
| Task 2 — QA | Sinh câu trả lời tiếng Việt có trích dẫn "Điều X" |
| Metric chính | **F2** (macro) — Recall quan trọng gấp đôi Precision |
| Ràng buộc model | < 14B params, open-source, phát hành trước 03/2026 |

### Định dạng `results.json`

```json
[
  {
    "id": 1,
    "question": "Doanh nghiệp nhỏ và vừa phải đáp ứng điều kiện nào để được hỗ trợ?",
    "answer": "Doanh nghiệp được hỗ trợ khi ... theo Điều 4, Luật Hỗ trợ DNNVV ...",
    "relevant_docs": ["04/2017/QH14|Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa"],
    "relevant_articles": ["04/2017/QH14|Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa|Điều 4"]
  }
]
```

---

## 2. Kiến trúc hệ thống

Lõi xử lý 4 tầng (file [src/pipeline.py](src/pipeline.py) cho batch, [src/service/core.py](src/service/core.py) cho serving):

```
Câu hỏi
  │
  ▼
[1] Hybrid Retrieval  ──  BM25 (sparse) + Dense (vietlegal-e5) + RRF fusion        top-100
  │                       FAISS (batch)  hoặc  Qdrant HNSW (production)
  ▼
[2] Cross-encoder Rerank  ──  BAAI/bge-reranker-v2-m3                               top-20
  ▼
[3] LLM Selector (CoT)  ──  qwen2.5 chọn TẬP điều liên quan (tối ưu F2)   floor=3, cap=8
  ▼
[4] Generator  ──  qwen2.5 viết câu trả lời văn xuôi, trích dẫn "Điều X"
  ▼
answer + relevant_articles + relevant_docs
```

Lớp serving (production demo) bọc thêm **Guardrails** quanh lõi:

```
Browser (app/static/index.html)
   │  SSE /chat/stream
   ▼
FastAPI (app/api.py) ── Input Guard ─► [1][2][3][4] ─► Output Guard ─► trả lời
                         (injection /        │            (citation verify,
                          off-topic /        ▼             PII, grounding)
                          moderation)   Qdrant + Ollama
```

5 trụ cột production (theo mentor R2AI Day3): **Trade-off** (ưu tiên Accuracy + chi phí thấp,
chấp nhận latency) · **Model Serving** (Ollama) · **Vector DB** (Qdrant HNSW, hybrid dense+sparse
RRF) · **Guardrails** input/output · **Docker** (compose 3 service).

---

## 3. Cấu trúc thư mục

```
bussiness-law-chatbot/
├── README.md                  # Tài liệu này
├── requirements.txt           # Phụ thuộc Python
├── Dockerfile                 # Image app (FastAPI)
├── docker-compose.yml         # Stack: qdrant + ollama (GPU) + app
├── .dockerignore / .gitignore / .env.example
│
├── docs/
│   ├── DATA.md                # Mô tả dữ liệu + link tải
│   └── MODEL.md               # Mô hình + checkpoint + link tải
│
├── src/
│   ├── pipeline.py            # Lõi batch 4 tầng (thi đấu)
│   ├── retrieval/             # bm25_retriever, dense_retriever, hybrid_search, qdrant_retriever
│   ├── reranker/              # reranker (cross-encoder), llm_reranker (LLM selector)
│   ├── generator/             # llm_generator (sinh câu trả lời, có streaming)
│   └── service/               # config, core (singleton serving), guardrails/
│
├── app/
│   ├── api.py                 # FastAPI: /, /health, /chat, /chat/stream
│   └── static/index.html      # Web UI chat
│
├── scripts/                   # Build corpus, build index, chạy pipeline, eval, migrate Qdrant
│
├── data/                      # CHỈ config nhỏ (embedding_config, bm25_vocab, scope_dropped_codes)
│   └── (faiss.index, bm25.pkl  ← tải từ bundle Drive)
├── corpus/corpus/             # (corpus_final.jsonl, *.json  ← tải từ bundle Drive)
└── datasets/                  # (R2AIStage1DATA.json  ← tải từ bundle Drive)
```

---

## 4. Yêu cầu môi trường

| Thành phần | Phiên bản / Ghi chú |
|---|---|
| Hệ điều hành | Linux / Windows 10+ / macOS |
| Python | **3.11** (Docker dùng `python:3.11-slim`) |
| GPU (khuyến nghị) | NVIDIA ≥ 6GB VRAM (chạy LLM). Không GPU vẫn chạy được (chậm hơn). |
| [Ollama](https://ollama.com) | Phục vụ LLM `qwen2.5` (local hoặc trong Docker) |
| Docker + Compose | Cho luồng demo production |
| NVIDIA Container Toolkit | Nếu chạy Ollama có GPU trong Docker |
| RAM | ≥ 8GB (build index cần nhiều hơn) |

Mô hình tải tự động khi chạy: `qwen2.5:7b` (Ollama), `mainguyen9/vietlegal-e5` &
`BAAI/bge-reranker-v2-m3` (HuggingFace). Chi tiết: [docs/MODEL.md](docs/MODEL.md).

---

## 5. Tải dữ liệu & checkpoint

Dữ liệu (corpus + index + input) đóng trong **`r2ai-data-bundle.zip`**, chia sẻ qua Drive:

**Link tải bundle dữ liệu:** `<<https://drive.google.com/file/d/1ep2Ep1dUMfZdfzkxKlGfCwAVFeghMwBP/view?usp=drive_link>>`

Giải nén vào **gốc dự án** (giữ nguyên cấu trúc bên trong zip):

```bash
# Từ thư mục bussiness-law-chatbot/
unzip /đường/dẫn/r2ai-data-bundle.zip -d .
```

Sau khi giải nén sẽ có:
```
data/faiss.index, data/bm25.pkl, data/bm25_vocab.json, data/embedding_config.json
corpus/corpus/corpus_final.jsonl, corpus/corpus/synthetic_qa.json, corpus/corpus/crossdoc_eval.json
datasets/R2AIStage1DATA.json
```

Nội dung & cấu trúc dữ liệu: xem [docs/DATA.md](docs/DATA.md).

---

## 6. Cài đặt & chạy lại từ đầu

### Cài thư mục dự án qua file nộp hoặc clone từ github: https://github.com/TranVu2005/bussiness-law-chatbot
### Bước chung: cài phụ thuộc + model

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# LLM qua Ollama
ollama pull qwen2.5:7b        # máy yếu/6GB: dùng qwen2.5:3b (chỉnh trong .env)
```

### Luồng A — Reproduce kết quả thi (batch)

```bash
# 1) Đã giải nén bundle (mục 5) -> đã có faiss.index, bm25.pkl, corpus_final.jsonl, R2AIStage1DATA.json
#    (Nếu muốn build index lại từ corpus thay vì dùng sẵn:)
#    python scripts/08_build_index.py

# 2) Chạy pipeline 2.000 câu (checkpoint mỗi 100 câu)
python scripts/10_run_pipeline.py

# 3) Kiểm tra định dạng output
python scripts/validate_output.py outputs/results.json
```

> Đánh giá retrieval (Recall@k, F2) trên tập eval: `python scripts/evaluate_retriever.py --n 200`

### Luồng B — Chatbot demo (production, Docker)

Yêu cầu: Docker + NVIDIA Container Toolkit.

```bash
cp .env.example .env

# 1) Khởi động Qdrant + Ollama (Ollama tự pull model lần đầu)
docker compose up -d qdrant ollama

# 2) Nạp vector store FAISS+BM25 -> Qdrant (CHẠY 1 LẦN; cần data/ + corpus/ đã giải nén)
docker compose run --rm app python scripts/11_migrate_to_qdrant.py --limit 2000   # smoke nhanh
docker compose run --rm app python scripts/11_migrate_to_qdrant.py                # full 248k

# 3) Bật app  ->  http://localhost:8000
docker compose up -d app

## 7. Kiểm thử & xử lý sự cố

```bash
# Windows PowerShell: dùng curl.exe (curl thường là alias Invoke-WebRequest)
curl.exe http://localhost:8000/health           # {"qdrant":true,"ollama":true}

# Hỏi thử (streaming)
curl.exe -N "http://localhost:8000/chat/stream?question=Doanh nghiệp nhỏ và vừa cần điều kiện gì để được hỗ trợ?"

# Parity Recall sau khi migrate Qdrant
python scripts/evaluate_retriever.py --retriever qdrant --n 200
```

| Triệu chứng | Xử lý |
|---|---|
| `/health` trả `qdrant:false` | Chưa migrate xong → chạy lại `scripts/11_migrate_to_qdrant.py` |
| `/chat` lỗi "collection not found" | Như trên — migrate trước khi chat |
| PowerShell `curl: URI prefix not recognized` | Dùng `curl.exe` (có `.exe`) và thêm `http://` |
| Hết VRAM | Đổi model sang `qwen2.5:3b` trong `.env` |
| Muốn chạy KHÔNG cần Qdrant | Đặt `RETRIEVER=faiss` trong `.env` (dùng `data/faiss.index` + `data/bm25.pkl` local) |

---

## 8. Tài liệu liên quan

- [docs/DATA.md](docs/DATA.md) — mô tả nguồn, cấu trúc, định dạng, cách truy cập dữ liệu.
- [docs/MODEL.md](docs/MODEL.md) — mô hình sử dụng, phiên bản checkpoint, cách tải/nạp.
