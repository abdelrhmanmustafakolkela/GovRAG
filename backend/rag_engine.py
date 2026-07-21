# === FILE: backend/rag_engine.py ===
"""
RAG Engine v7  —  الـ Pipeline الكاملة المطوّرة
================================================

Sequential Chain الجديدة:

  user_question
      │
      ▼ [Step 1] QueryUnderstandingChain
      │          intent / location / age / refined_question
      │
      ▼ [Step 2] QueryTransformer (Encoder → HyDE / MultiQuery / StepBack)
      │          transformed_embedding
      │
      ▼ [Step 3] Hybrid Search (Similarity + BM25 → RRF Fusion)
      │          ranked service_ids
      │
      ▼ [Step 4] Data Layer  (S3 + SQL) — جلب الـ services الكاملة
      │
      ▼ [Step 5] Re-Rank  (CrossEncoder → LLM → Score)
      │          reranked services
      │
      ▼ [Step 6] Context Optimizer  (dedup / token budget / format)
      │          context_text
      │
      ▼ [Step 7] Prompt Builder + LLM + Output Parser
      │          answer
      │
      ▼ structured response dict
"""

import time
import logging
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from embeddings import EmbeddingGenerator
from data_layer import DataLayer
from chunker import VectorStore
from query_transformer import QueryTransformer
from hybrid_search import HybridSearch
from reranker import Reranker
from context_optimizer import ContextOptimizer
from query_understanding import QueryUnderstandingChain, SimpleQueryUnderstanding, QueryContext
from prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_PERSONAL,
    format_fallback_note,
    parse_and_execute_tool_calls,
    ERROR_NO_RESULTS,
    ERROR_GENERAL,
    ERROR_UNRELATED,
)

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    RAG Engine v7  مع الـ pipeline الكاملة:
    QueryUnderstanding → Encoder + QueryTransformer →
    HybridSearch → DataLayer → Reranker → ContextOptimizer →
    PromptBuilder → LLM → OutputParser
    """

    def __init__(
        self,
        data_layer:      DataLayer,
        embedder:        EmbeddingGenerator,
        vector_store:    VectorStore,
        model:           str   = "llama3.2",
        ollama_base_url: str   = "http://localhost:11434",
        temperature:     float = 0.1,
    ):
        self.data_layer   = data_layer
        self.embedder     = embedder
        self.vs           = vector_store
        self.model        = model

        # ── LLM ──────────────────────────────────────────────────────
        self.llm = ChatOllama(
            model=model,
            base_url=ollama_base_url,
            temperature=temperature,
        )

        # ── Generation Prompts ────────────────────────────────────────
        self.prompt_general = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human",
             "الدولة: {country}\n"
             "المحافظة: {location}\n\n"
             "سؤال المواطن: {user_question}\n\n"
             "معلومات الخدمات المسترجعة:\n{retrieved_context}\n\n"
             "{fallback_note}"
             "بناءً على المعلومات المقدمة فقط، أجب بشكل واضح ومرتب."),
        ])

        self.prompt_personal = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT_PERSONAL),
            ("human",
             "حالة المواطن: {user_question}\n"
             "السن المذكور: {user_age}\n\n"
             "معلومات الخدمات المسترجعة:\n{retrieved_context}\n\n"
             "{fallback_note}"
             "بناءً على المعلومات المقدمة، وضّح هل الشخص مؤهل وما هي الشروط."),
        ])

        self.chain_general  = self.prompt_general  | self.llm | StrOutputParser()
        self.chain_personal = self.prompt_personal | self.llm | StrOutputParser()

        # ── Pipeline Components ───────────────────────────────────────

        # Query Understanding
        try:
            self.qu_chain = QueryUnderstandingChain(
                model=model, ollama_base_url=ollama_base_url, temperature=0.0,
            )
            logger.info("QueryUnderstandingChain (LLM) loaded.")
        except Exception as e:
            logger.warning(f"QueryUnderstandingChain failed: {e} — SimpleQU fallback")
            self.qu_chain = SimpleQueryUnderstanding()

        # Query Transformer (Encoder + HyDE/MultiQuery/StepBack)
        try:
            self.query_transformer = QueryTransformer(
                embedder=embedder, model=model, ollama_base_url=ollama_base_url,
            )
        except Exception as e:
            logger.warning(f"QueryTransformer init failed: {e}")
            self.query_transformer = None

        # Hybrid Search — يُبنى بعد تحميل البيانات
        self._hybrid_search: HybridSearch | None = None

        # Re-ranker
        self.reranker = Reranker(llm=self.llm)

        # Context Optimizer
        self.ctx_optimizer = ContextOptimizer(token_budget=2000, max_sources=5)

        logger.info(f"RAGEngine v7 ready — model={model} @ {ollama_base_url}")

    # ── Initialize Hybrid Search ──────────────────────────────────────

    def init_hybrid_search(self) -> None:
        """يُبني الـ HybridSearch بعد تحميل البيانات من DataLayer."""
        corpus = self.data_layer.get_all_services()
        self._hybrid_search = HybridSearch(
            vector_store=self.vs,
            embedder=self.embedder,
            bm25_corpus=corpus,
        )
        logger.info(f"HybridSearch initialized with {len(corpus)} services.")

    # ══════════════════════════════════════════════════════════════════
    #  Pipeline Steps
    # ══════════════════════════════════════════════════════════════════

    # Step 1
    def understand(self, question: str) -> QueryContext:
        try:
            return self.qu_chain.run(question)
        except Exception as e:
            logger.error(f"QueryUnderstanding error: {e}")
            return SimpleQueryUnderstanding().run(question)

    # Step 2: Encoder + QueryTransformer
    def encode_query(self, ctx: QueryContext, strategy: str = "auto") -> tuple[list[float], str]:
        """
        يحوّل السؤال لـ embedding محسّن.
        Returns: (embedding, strategy_used)
        """
        if self.query_transformer:
            return self.query_transformer.transform(
                question=ctx.refined_question,
                intent=ctx.intent,
                strategy=strategy,
            )
        return self.embedder.encode(ctx.refined_question), "direct"

    # Step 3: Hybrid Search
    def hybrid_retrieve(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 10,
        location: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        يرجع top_k نتائج من الـ Hybrid Search.
        كل نتيجة: {service_id, rrf_score, similarity_score, bm25_score}
        """
        if self._hybrid_search is None:
            self.init_hybrid_search()

        results = self._hybrid_search.search(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            location_filter=location,
        )

        # Fallback: لو مفيش نتائج → retry بدون location
        if not results and location:
            logger.info(f"Hybrid fallback — no results for [{location}]")
            results = self._hybrid_search.search(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k,
            )
            return results, True

        return results, False

    # Step 4: Data Layer Fetch
    def fetch_services(self, search_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """يجلب الـ service records الكاملة من الـ DataLayer."""
        sids = [r["service_id"] for r in search_results if r.get("service_id")]
        if not sids:
            return []
        services = self.data_layer.get_services_by_ids(sids)

        # أضف الـ hybrid scores على كل service
        score_map = {r["service_id"]: r for r in search_results}
        for svc in services:
            sr = score_map.get(svc["id"], {})
            svc["rrf_score"]        = sr.get("rrf_score", 0.0)
            svc["similarity_score"] = sr.get("similarity_score", 0.0)
            svc["bm25_score"]       = sr.get("bm25_score", 0.0)

        return services

    # Step 5: Re-rank
    def rerank(self, query: str, services: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        return self.reranker.rerank(query=query, candidates=services, top_k=top_k)

    # Step 6: Context Optimization
    def optimize_context(
        self,
        services: list[dict[str, Any]],
        query: str,
        location: str | None,
        intent: str,
    ) -> tuple[str, dict]:
        return self.ctx_optimizer.optimize(
            services=services,
            query=query,
            location=location,
            intent=intent,
        )

    # Step 7: Generate
    def generate(
        self,
        ctx:          QueryContext,
        context_text: str,
        is_fallback:  bool = False,
    ) -> tuple[str, list[dict]]:
        if not context_text or context_text.startswith("لا توجد"):
            return ERROR_NO_RESULTS, []

        fallback_note = (
            format_fallback_note(ctx.location) + "\n\n"
            if (is_fallback and ctx.location) else ""
        )
        effective_loc = ctx.location or "غير محدد"

        try:
            if ctx.intent == "personal_case":
                raw = self.chain_personal.invoke({
                    "user_question":     ctx.original_question,
                    "user_age":          str(ctx.user_age) if ctx.user_age else "غير مذكور",
                    "retrieved_context": context_text,
                    "fallback_note":     fallback_note,
                })
            else:
                raw = self.chain_general.invoke({
                    "user_question":     ctx.refined_question,
                    "retrieved_context": context_text,
                    "fallback_note":     fallback_note,
                    "country":           "جمهورية مصر العربية",
                    "location":          effective_loc,
                })

            answer, tools_log = parse_and_execute_tool_calls(raw, [])
            return answer.strip(), tools_log

        except Exception as e:
            logger.error(f"Generation error: {e}")
            if "connection" in str(e).lower():
                return "عذراً، لا يمكن الاتصال بـ Ollama. شغّله بالأمر: ollama serve", []
            return ERROR_GENERAL, []

    # ══════════════════════════════════════════════════════════════════
    #  Full Pipeline
    # ══════════════════════════════════════════════════════════════════

    def query(
        self,
        user_question:  str,
        top_k:          int  = 5,
        location:       str | None = None,
        query_strategy: str = "auto",
    ) -> dict[str, Any]:
        """
        Pipeline كاملة:
        understand → encode → hybrid_search → fetch → rerank → optimize → generate
        """
        start = time.perf_counter()

        # ── Step 1: Query Understanding ──────────────────────────────
        ctx = self.understand(user_question)

        if not ctx.is_eligible_query:
            return self._build_response(
                answer=ERROR_UNRELATED, sources=[], scores=[],
                ctx=ctx, is_fallback=False, latency=start,
                strategy="none", ctx_meta={},
            )

        effective_location = location if location is not None else ctx.location

        # ── Step 2: Encode + Transform ───────────────────────────────
        query_embedding, strategy = self.encode_query(ctx, strategy=query_strategy)

        # ── Step 3: Hybrid Search ─────────────────────────────────────
        search_results, is_fallback = self.hybrid_retrieve(
            query=ctx.refined_question,
            query_embedding=query_embedding,
            top_k=top_k * 2,
            location=effective_location,
        )

        if not search_results:
            return self._build_response(
                answer=ERROR_NO_RESULTS, sources=[], scores=[],
                ctx=ctx, is_fallback=is_fallback, latency=start,
                strategy=strategy, ctx_meta={},
            )

        # ── Step 4: Fetch full service records ────────────────────────
        services = self.fetch_services(search_results)

        # ── Step 5: Re-rank ───────────────────────────────────────────
        reranked = self.rerank(
            query=ctx.refined_question,
            services=services,
            top_k=top_k,
        )

        # ── Step 6: Context Optimization ─────────────────────────────
        context_text, ctx_meta = self.optimize_context(
            services=reranked,
            query=ctx.refined_question,
            location=effective_location,
            intent=ctx.intent,
        )

        # ── Step 7: Generate ──────────────────────────────────────────
        answer, tools_log = self.generate(ctx, context_text, is_fallback)

        # ── Confidence Score ──────────────────────────────────────────
        scores = [r.get("rerank_score", r.get("rrf_score", 0.0)) for r in reranked]
        confidence = self._calc_confidence(scores, is_fallback, ctx, len(reranked))

        # ── Log to DataLayer ──────────────────────────────────────────
        latency_ms = int((time.perf_counter() - start) * 1000)
        self.data_layer.log_query(
            question=user_question,
            refined_q=ctx.refined_question,
            intent=ctx.intent,
            location=effective_location,
            strategy=strategy,
            latency_ms=latency_ms,
            confidence=confidence,
            sources_count=len(reranked),
            is_fallback=is_fallback,
        )

        return self._build_response(
            answer=answer,
            sources=reranked,
            scores=scores,
            ctx=ctx,
            is_fallback=is_fallback,
            latency=start,
            strategy=strategy,
            ctx_meta=ctx_meta,
            tools_log=tools_log,
            confidence=confidence,
        )

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _calc_confidence(
        scores: list[float],
        is_fallback: bool,
        ctx: QueryContext,
        n_sources: int,
    ) -> float:
        if not scores:
            return 0.0
        top = sorted(scores, reverse=True)[:2]
        base = sum(top) / len(top)
        penalty = (0.15 if is_fallback else 0.0) + max(0, (3 - n_sources)) * 0.05
        bonus   = 0.05 if ctx.refined_question != ctx.original_question else 0.0
        return round(max(0.0, min(1.0, base - penalty + bonus)), 4)

    @staticmethod
    def _build_response(
        answer: str,
        sources: list,
        scores: list,
        ctx: QueryContext,
        is_fallback: bool,
        latency,
        strategy: str,
        ctx_meta: dict,
        tools_log: list = None,
        confidence: float = 0.0,
    ) -> dict[str, Any]:
        import time
        latency_ms = int((time.perf_counter() - latency) * 1000)
        # clean sources (remove heavy fields)
        clean_sources = []
        for s in sources:
            cs = {k: v for k, v in s.items() if k not in ("embedding",)}
            clean_sources.append(cs)

        return {
            "answer":            answer,
            "sources":           clean_sources,
            "similarity_scores": scores,
            "confidence_score":  confidence,
            "latency_ms":        latency_ms,
            "model":             "",           # يُملأ في main.py بعد الإرجاع
            "intent":            ctx.intent,
            "location_used":     ctx.location,
            "is_fallback":       is_fallback,
            "refined_question":  ctx.refined_question,
            "tools_executed":    tools_log or [],
            "query_strategy":    strategy,
            "context_meta":      ctx_meta,
        }
