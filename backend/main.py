# === FILE: backend/main.py ===
"""
FastAPI app — بوابة الخدمات الحكومية الذكية  v7
=================================================
Stack: LangChain + Ollama + ChromaDB (VectorDB) + SQLite + S3 + sentence-transformers

Pipeline الجديدة:
  QueryUnderstanding → Encoder + QueryTransformer (HyDE/MultiQuery/StepBack)
  → HybridSearch (Similarity + BM25 + RRF)
  → DataLayer (S3 + SQL)
  → DocumentLoader
  → Reranker (CrossEncoder)
  → ContextOptimizer
  → PromptBuilder → LLM → Output
"""

import os
import time
import logging
from contextlib import asynccontextmanager

import dotenv
dotenv.load_dotenv()

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from embeddings import EmbeddingGenerator
from data_layer import DataLayer
from chunker import VectorStore
from document_loader import DocumentLoader
from rag_engine import RAGEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────
DB_PATH         = os.getenv("DB_PATH",         "gov_rag.db")
CHROMA_PATH     = os.getenv("CHROMA_PATH",      "chroma_db")
S3_BUCKET       = os.getenv("S3_BUCKET",        "")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",     "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL",  "http://localhost:11434")

data_layer: DataLayer | None  = None
rag:        RAGEngine | None  = None


# ── Lifespan ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global data_layer, rag

    logger.info("🚀 Starting RAG API v7  [Hybrid + Rerank + ChromaDB + S3]")

    # 1. DataLayer (SQL + S3)
    data_layer = DataLayer(db_path=DB_PATH, s3_bucket=S3_BUCKET)
    data_layer.connect()

    # 2. Embedder
    embedder = EmbeddingGenerator()

    # 3. VectorStore (ChromaDB)
    vector_store = VectorStore(persist_path=CHROMA_PATH)

    # 4. RAG Engine
    rag = RAGEngine(
        data_layer=data_layer,
        embedder=embedder,
        vector_store=vector_store,
        model=OLLAMA_MODEL,
        ollama_base_url=OLLAMA_BASE_URL,
    )

    # 5. Build HybridSearch index من البيانات الموجودة
    rag.init_hybrid_search()

    logger.info(f"✅ RAG Engine v7 ready — model={OLLAMA_MODEL}")
    yield

    if data_layer:
        data_layer.disconnect()
    logger.info("👋 Shutdown complete.")


# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="بوابة الخدمات الحكومية الذكية",
    description="Hybrid Search + Rerank + ChromaDB + S3 + LangChain + Ollama",
    version="7.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=False,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_candidates = [
    os.path.join(BASE_DIR, "..", "frontend"),
    os.path.join(BASE_DIR, "frontend"),
    BASE_DIR,
]
FRONTEND_DIR = next(
    (p for p in _candidates if os.path.isfile(os.path.join(p, "index.html"))),
    BASE_DIR,
)
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ── Schemas ───────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question:  str        = Field(..., min_length=3)
    user_type: str        = Field(default="مواطن")
    top_k:     int        = Field(default=5, ge=1, le=10)
    location:  str | None = Field(
        default=None,
        description="تصفية حسب المحافظة — اتركه فارغاً للكشف التلقائي",
    )
    strategy: str = Field(
        default="auto",
        description="استراتيجية الـ Query Transformer: auto | hyde | multi_query | step_back | direct",
    )


class QueryResponse(BaseModel):
    answer:            str
    sources:           list[dict]
    similarity_scores: list[float]
    latency_ms:        int
    user_type:         str
    model:             str
    intent:            str        = "gov_service"
    location_used:     str | None = None
    is_fallback:       bool       = False
    refined_question:  str        = ""
    confidence_score:  float      = 0.0
    tools_executed:    list[dict] = []
    query_strategy:    str        = "auto"
    context_meta:      dict       = {}


# ── Middleware ────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = int((time.perf_counter() - start) * 1000)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} | {ms}ms")
    return response


# ── Endpoints ─────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    index = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.isfile(index):
        return FileResponse(index, media_type="text/html")
    return {
        "message": "بوابة الخدمات الحكومية v7 — API يعمل ✅",
        "model": OLLAMA_MODEL,
        "version": "7.0.0",
    }


@app.get("/api/health", tags=["System"])
async def health_check():
    try:
        services = data_layer.get_all_services()
        vec_count = rag.vs.count() if rag else 0
        return {
            "status":         "ok",
            "services_count": len(services),
            "vector_chunks":  vec_count,
            "model":          OLLAMA_MODEL,
            "ollama_url":     OLLAMA_BASE_URL,
            "version":        "7.0.0",
            "pipeline": [
                "query_understanding",
                "encoder + query_transformer (HyDE/MultiQuery/StepBack)",
                "hybrid_search (similarity + BM25 + RRF)",
                "data_layer (S3 + SQL)",
                "document_loader",
                "reranker (CrossEncoder)",
                "context_optimizer",
                "prompt_builder + llm + output",
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query", response_model=QueryResponse, tags=["RAG"])
async def query_services(body: QueryRequest):
    """
    Pipeline الكاملة:
    1. فهم السؤال
    2. Encode + Query Transform (HyDE / Multi-Query / Step-Back)
    3. Hybrid Search (Similarity + BM25 → RRF)
    4. Fetch من DataLayer (S3 + SQL)
    5. Re-rank (CrossEncoder)
    6. Context Optimization
    7. Prompt Build + LLM + Output
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready.")

    result = rag.query(
        user_question=body.question,
        top_k=body.top_k,
        location=body.location or None,
        query_strategy=body.strategy,
    )
    result["model"] = OLLAMA_MODEL
    return QueryResponse(**result, user_type=body.user_type)


@app.get("/api/services", tags=["Services"])
async def list_services():
    svcs = data_layer.get_all_services()
    return {"total": len(svcs), "services": svcs}


@app.get("/api/services/{service_id}", tags=["Services"])
async def get_service(service_id: int):
    svcs = data_layer.get_services_by_ids([service_id])
    if not svcs:
        raise HTTPException(status_code=404, detail=f"الخدمة {service_id} غير موجودة.")
    return svcs[0]


@app.post("/api/seed", tags=["System"])
async def seed_database():
    """يزرع البيانات الأساسية ويبني الـ VectorDB."""
    try:
        from kolkela_data import get_all_services
        services_data = get_all_services()

        data_layer.clear_services()
        for svc in services_data:
            data_layer.insert_service(svc)

        # بناء VectorStore
        all_svcs = data_layer.get_all_services()
        rag.vs.clear()
        rag.vs.upsert_services(all_svcs, rag.embedder)

        # إعادة بناء HybridSearch
        rag.init_hybrid_search()

        return {
            "status":        "success",
            "services_count": len(all_svcs),
            "vector_chunks":  rag.vs.count(),
        }
    except Exception as e:
        logger.error(f"Seed failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/documents/upload", tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """يرفع ملف (JSON/CSV/PDF) ويُدخل خدماته في قاعدة البيانات."""
    try:
        import tempfile, shutil
        suffix = "." + file.filename.rsplit(".", 1)[-1].lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        loader = DocumentLoader()
        count = loader.load_and_insert(tmp_path, data_layer)

        # إعادة بناء الـ indexes
        all_svcs = data_layer.get_all_services()
        rag.vs.upsert_services(all_svcs, rag.embedder)
        rag.init_hybrid_search()

        return {
            "status":         "success",
            "inserted":       count,
            "filename":       file.filename,
            "services_total": len(all_svcs),
            "vector_chunks":  rag.vs.count(),
        }
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
