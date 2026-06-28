"""
FastAPI serving layer cho R2AI Legal Chatbot (demo/portfolio).

Endpoints:
  GET  /                -> chat UI (static)
  GET  /health          -> readiness: Qdrant + Ollama reachable
  POST /chat            -> trả lời đầy đủ (JSON)
  GET  /chat/stream     -> stream token (SSE) qua StreamingResponse

Mỗi request đi qua: Input Guard -> retrieve/select -> Generator -> Output Guard.
"""
import json
import os
import sys

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.service.config import settings          # noqa: E402
from src.service.core import get_core            # noqa: E402

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])
app = FastAPI(title="R2AI Legal Chatbot")
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Quá nhiều yêu cầu, thử lại sau."})


class ChatRequest(BaseModel):
    question: str
    id: int | None = None


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    status = {"qdrant": False, "ollama": False, "retriever": settings.retriever}
    try:
        from qdrant_client import QdrantClient
        c = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=5)
        status["qdrant"] = c.collection_exists(settings.qdrant_collection)
    except Exception as e:
        status["qdrant_error"] = str(e)
    try:
        import ollama
        ollama.Client(host=settings.ollama_host).list()
        status["ollama"] = True
    except Exception as e:
        status["ollama_error"] = str(e)
    ok = (status["qdrant"] or settings.retriever == "faiss") and status["ollama"]
    return JSONResponse(status_code=200 if ok else 503, content=status)


@app.post("/chat")
@limiter.limit(settings.rate_limit)
def chat(request: Request, body: ChatRequest):
    return get_core().answer(body.question, qid=body.id)


@app.get("/chat/stream")
@limiter.limit(settings.rate_limit)
def chat_stream(request: Request, question: str, id: int | None = None):
    def event_gen():
        for event in get_core().stream(question, qid=id):
            yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static assets (sau các route để '/' không bị nuốt)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
