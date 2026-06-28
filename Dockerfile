# R2AI Legal Chatbot — app container (FastAPI).
# LLM chạy ở service ollama (GPU); container này chỉ embedding + rerank trên CPU.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Torch bản CPU (nhẹ) — embedding/reranker chạy CPU theo trade-off demo
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
