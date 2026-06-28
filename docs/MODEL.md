# Mô hình sử dụng & Checkpoint

## 1. Thông tin mô hình

Hệ thống **không fine-tune** — sử dụng các mô hình **pretrained open-source**, đáp ứng ràng
buộc cuộc thi (< 14B params, mã nguồn mở, phát hành trước 01/03/2026).

| Vai trò                       | Mô hình                   | Nguồn                                                               | Kích thước  | Ghi chú                                              |
| ----------------------------- | ------------------------- | ------------------------------------------------------------------- | ----------- | ---------------------------------------------------- |
| Sinh câu trả lời (Generator)  | `qwen2.5:7b`              | Ollama / [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7B (Q4_K_M) | temperature 0.1, num_ctx 8192                        |
| Chọn điều luật (LLM Selector) | `qwen2.5:7b`              | Ollama                                                              | 7B          | CoT, temperature 0.0                                 |
| Embedding (Dense retrieval)   | `mainguyen9/vietlegal-e5` | HuggingFace                                                         | ~560M       | 1024-d, prefix `query:`/`passage:`, chuẩn hoá vector |
| Rerank (Cross-encoder)        | `BAAI/bge-reranker-v2-m3` | HuggingFace                                                         | ~568M       | chấm lại top-100 → top-20                            |

> Qwen2.5 phát hành 09/2024 (Apache-2.0); vietlegal-e5 & bge-reranker-v2-m3 đều open-source
> phát hành trước 03/2026 — thoả ràng buộc.

Cấu hình model đọc từ biến môi trường (xem [.env.example](../.env.example)). Máy GPU 6GB
thiếu VRAM cho 7B: đặt `SELECTOR_MODEL=qwen2.5:3b` và `GENERATOR_MODEL=qwen2.5:3b`.

### Phân bổ tài nguyên (RTX 3050 6GB)

| Thành phần                    | Thiết bị | VRAM/RAM   |
| ----------------------------- | -------- | ---------- |
| LLM `qwen2.5:7b` (Q4_K_M)     | GPU      | ~4.5GB     |
| Embedding `vietlegal-e5`      | CPU      | ~1.1GB RAM |
| Reranker `bge-reranker-v2-m3` | CPU      | ~0.6GB RAM |

## 2. Phiên bản checkpoint

- **LLM (Ollama):** tag `qwen2.5:7b`. Ghi lại digest chính xác để cố định phiên bản:
  ```bash
  ollama show qwen2.5:7b        # xem digest/parameter/quantization
  ```
- **Embedding / Reranker (HuggingFace):** tải theo model ID ở bảng trên. Để cố định, ghi lại
  commit revision (trang model → tab _Files and versions_) và truyền `revision=...` khi load
  nếu cần tái hiện tuyệt đối.
- **Checkpoint của đội (artefact tự build):** không có trọng số fine-tune; "checkpoint" của hệ
  thống là **chỉ mục đã xây dựng** — `data/faiss.index` (dense) + `data/bm25.pkl` (sparse) —
  được tạo từ corpus bằng `scripts/08_build_index.py`. Hai file này nằm trong bundle dữ liệu.

## 3. Hướng dẫn tải & sử dụng

### Mô hình pretrained (tải tự động)

```bash
# LLM
ollama pull qwen2.5:7b

# Embedding + Reranker: tự tải về HuggingFace cache ở lần chạy đầu (cần internet).
# (Tuỳ chọn) tải trước:
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('mainguyen9/vietlegal-e5'); CrossEncoder('BAAI/bge-reranker-v2-m3')"
```

### Checkpoint chỉ mục (artefact của đội) — qua Drive

> **Link tải `r2ai-data-bundle.zip` (chứa faiss.index + bm25.pkl + config):**
> `<<https://drive.google.com/file/d/1ep2Ep1dUMfZdfzkxKlGfCwAVFeghMwBP/view?usp=drive_link>>`

```bash
# Giải nén vào gốc dự án -> có data/faiss.index, data/bm25.pkl, data/embedding_config.json
unzip r2ai-data-bundle.zip -d /đường/dẫn/bussiness-law-chatbot/
```

Sau khi có chỉ mục + model, hệ thống sẵn sàng chạy theo [README.md](../README.md) mục 6
(Luồng A batch hoặc Luồng B demo). Với demo Qdrant, chạy `scripts/11_migrate_to_qdrant.py`
một lần để nạp chỉ mục từ `faiss.index` + `bm25.pkl` vào Qdrant.
