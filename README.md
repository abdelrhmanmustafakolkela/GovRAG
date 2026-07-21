# Kolkela — Government Services RAG Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system that answers citizen questions about government services (e.g. passport renewal, ID requirements, eligibility for minors) using a full hybrid-search pipeline instead of a single naive vector lookup.

Built to explore what a **real-world RAG system** looks like beyond "embed and cosine-search": query understanding, query transformation, hybrid retrieval, re-ranking, and context optimization — each as an isolated, testable stage.

---

## Why this project

Most RAG demos stop at "chunk it, embed it, search it." Kolkela pushes further into the parts that actually determine answer quality in production:

- Different query types need different retrieval strategies (a factual question ≠ a personal-case question), so the pipeline **classifies intent first** and adapts.
- Similarity search alone misses exact keyword matches (e.g. service names, IDs) — so retrieval is **hybrid** (dense + BM25) and fused with **Reciprocal Rank Fusion**.
- Top-k similarity results aren't always the most relevant — so a **CrossEncoder re-ranker** (with LLM and score fallbacks) reorders them before they reach the LLM.
- LLMs have limited, expensive context — so a dedicated **Context Optimizer** deduplicates, budgets tokens, and boosts location-relevant results before prompting.

---

## Pipeline

```
user_question
    │
    ▼ [1] Query Understanding      → intent / location / age / refined_question
    │
    ▼ [2] Query Transformation
    │      • HyDE          (gov_service queries)   → embeds a hypothetical answer
    │      • Step-Back     (personal-case queries)  → generalizes ("I'm 17" → "requirements for minors")
    │      • Multi-Query   (general_info queries)   → averages 3 reformulations
    │
    ▼ [3] Hybrid Search
    │      • Dense similarity   (ChromaDB / HNSW)     weight 0.6
    │      • BM25                (rank_bm25)           weight 0.4
    │      • Reciprocal Rank Fusion → ranked service IDs
    │
    ▼ [4] Data Layer  (SQL + S3)
    │      • SQL  → metadata & query logs
    │      • S3   → source documents, chunk snapshots, audit logs
    │
    ▼ [5] Document Loader          → JSON / CSV / PDF ingestion
    │
    ▼ [6] Re-Ranker
    │      • CrossEncoder (sentence-transformers)
    │      • LLM fallback
    │      • Score fallback
    │
    ▼ [7] Context Optimizer
    │      • Deduplication
    │      • Token budget (2000 tokens)
    │      • Location boosting
    │      • Structured formatting
    │
    ▼ [8] Prompt Builder → LLM (Ollama) → Output Parser
    │
    ▼ structured response
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| LLM orchestration | LangChain + Ollama (`llama3.2`) |
| Embeddings | sentence-transformers |
| Vector store | ChromaDB (HNSW) |
| Keyword search | BM25 (`rank_bm25`) |
| Re-ranking | CrossEncoder |
| Storage | SQL + S3 (mock for dev, AWS S3 for prod) |
| Document ingestion | JSON / CSV / PDF (`pypdf`) |
| Testing | pytest, pytest-asyncio |

---

## Getting Started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama
ollama serve
ollama pull llama3.2

# 3. Run the API
cd backend
uvicorn main:app --reload --port 8000

# 4. Seed data + build the vector store
curl -X POST http://localhost:8000/api/seed

# 5. Ask a question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I renew my passport in Cairo?", "top_k": 5}'
```

### Environment Variables (`.env`)

```env
DB_PATH=gov_rag.db
CHROMA_PATH=chroma_db
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434

# S3 (optional — production)
S3_BUCKET=
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_DEFAULT_REGION=us-east-1

# S3 Mock (development)
S3_MOCK_ROOT=data/s3_mock
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | System status + chunk count |
| POST | `/api/query` | Run a question through the full pipeline |
| GET | `/api/services` | List all services |
| GET | `/api/services/{id}` | Get a single service |
| POST | `/api/seed` | Seed data + build the vector store |
| POST | `/api/documents/upload` | Upload a JSON / CSV / PDF document |

---

## Project Structure

```
backend/
├── main.py                  # FastAPI app & routes
├── query_understanding.py   # Intent / entity extraction
├── query_transformer.py     # HyDE / Multi-Query / Step-Back
├── hybrid_search.py         # Dense + BM25 + RRF fusion
├── reranker.py              # CrossEncoder / LLM / score re-ranking
├── context_optimizer.py     # Dedup, token budgeting, formatting
├── data_layer.py            # SQL + S3 access
├── document_loader.py       # JSON / CSV / PDF ingestion
├── chunker.py                # Chunking strategy
├── embeddings.py             # Embedding model wrapper
├── database.py                # SQL schema & connection
├── prompts.py                 # Prompt templates
└── test_project.py            # Test suite
```

---

## Roadmap

- [ ] Swap SQLite for a managed Postgres instance
- [ ] Add evaluation harness (retrieval precision/recall, answer faithfulness)
- [ ] Multi-turn conversation memory
- [ ] Deploy behind auth + rate limiting
