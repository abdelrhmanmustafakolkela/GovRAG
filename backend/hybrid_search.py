# === FILE: backend/hybrid_search.py ===
"""
Hybrid Search
=============
يجمع بين:
  1. Similarity Search  → ChromaDB (dense vectors / cosine)
  2. BM25 Search        → rank_bm25 (sparse / keyword)

ثم يدمجهم بـ Reciprocal Rank Fusion (RRF).

RRF Score = Σ 1 / (k + rank_i)
  - k = 60 (ثابت يمنع over-dominance للنتائج الأولى)
  - يعطي كل مصدر نفس الوزن بغض النظر عن الـ score المطلق

الناتج: list مرتبة من service_ids مع combined score.
"""

import math
import logging
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class HybridSearch:
    """
    يدمج البحث الـ dense والـ sparse.

    يحتاج:
      - vector_store: VectorStore instance
      - embedder:     EmbeddingGenerator instance
      - bm25_corpus:  list[dict] — الخدمات (يُبنى منها الـ BM25 index)
    """

    # ── RRF constant ──
    K = 60

    def __init__(self, vector_store, embedder, bm25_corpus: list[dict[str, Any]]):
        self.vs = vector_store
        self.embedder = embedder
        self._corpus = bm25_corpus  # نحتفظ بالـ corpus للفلترة بالموقع
        self._build_bm25(bm25_corpus)
        logger.info(f"HybridSearch ready — BM25 corpus size={len(bm25_corpus)}")

    # ── BM25 Build ────────────────────────────────────────────────────

    def _build_bm25(self, corpus: list[dict[str, Any]]) -> None:
        """
        يبني BM25 index من الـ full_text chunks.
        يحفظ mapping: index → service_id
        """
        self._bm25_ids: list[int] = []
        tokenized: list[list[str]] = []

        for svc in corpus:
            sid = svc.get("id", 0)
            # full_text = كل حقول الخدمة دمجها
            text = self._service_to_text(svc)
            tokens = self._tokenize(text)
            tokenized.append(tokens)
            self._bm25_ids.append(sid)

        if tokenized:
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None
        logger.debug(f"BM25 index built with {len(tokenized)} documents.")

    def rebuild(self, new_corpus: list[dict[str, Any]]) -> None:
        """يعيد بناء الـ BM25 index بعد تحديث البيانات."""
        self._corpus = new_corpus
        self._build_bm25(new_corpus)

    # ── Main Search ──────────────────────────────────────────────────

    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        location_filter: str | None = None,
        similarity_weight: float = 0.6,
        bm25_weight: float = 0.4,
    ) -> list[dict[str, Any]]:
        """
        يرجع top_k نتائج مدموجة.
        كل نتيجة: {service_id, rrf_score, similarity_score, bm25_score}
        """
        # ── 1. Similarity Search (Chroma) ──────────────────────────────
        chroma_where = None
        sim_results = self.vs.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k * 3,   # نجيب أكتر وبعدين نفلتر
            where=chroma_where,
        )

        # نجمع الـ service_ids الفريدة مع أعلى score
        sim_by_sid: dict[int, float] = {}
        for r in sim_results:
            sid = r.get("service_id")
            if sid is None:
                continue
            sim_by_sid[sid] = max(sim_by_sid.get(sid, 0.0), r["score"])

        # ── 2. BM25 Search ─────────────────────────────────────────────
        bm25_by_sid: dict[int, float] = {}
        if self._bm25 is not None:
            tokens = self._tokenize(query)
            scores = self._bm25.get_scores(tokens)
            for idx, score in enumerate(scores):
                if score > 0:
                    sid = self._bm25_ids[idx]
                    bm25_by_sid[sid] = max(bm25_by_sid.get(sid, 0.0), float(score))

        # ── 3. RRF Fusion ──────────────────────────────────────────────
        all_sids = set(sim_by_sid.keys()) | set(bm25_by_sid.keys())

        # رتّب كل قائمة للحصول على الـ rank
        sim_ranked = sorted(sim_by_sid.items(), key=lambda x: x[1], reverse=True)
        bm25_ranked = sorted(bm25_by_sid.items(), key=lambda x: x[1], reverse=True)

        sim_rank: dict[int, int]  = {sid: i + 1 for i, (sid, _) in enumerate(sim_ranked)}
        bm25_rank: dict[int, int] = {sid: i + 1 for i, (sid, _) in enumerate(bm25_ranked)}

        rrf_scores: dict[int, float] = {}
        for sid in all_sids:
            rrf = 0.0
            if sid in sim_rank:
                rrf += similarity_weight / (self.K + sim_rank[sid])
            if sid in bm25_rank:
                rrf += bm25_weight / (self.K + bm25_rank[sid])
            rrf_scores[sid] = rrf

        # ── 4. Location Filter ─────────────────────────────────────────
        if location_filter:
            location_sids = {
                svc["id"] for svc in self._corpus
                if location_filter in " ".join(
                    svc.get("locations", []) if isinstance(svc.get("locations"), list)
                    else [str(svc.get("locations", ""))]
                )
            }
            sorted_sids = [(sid, score) for sid, score in sorted_sids if sid in location_sids]

        # ── 5. Sort + Return ───────────────────────────────────────────
        sorted_sids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for sid, rrf in sorted_sids[:top_k]:
            results.append({
                "service_id":       sid,
                "rrf_score":        round(rrf, 6),
                "similarity_score": round(sim_by_sid.get(sid, 0.0), 4),
                "bm25_score":       round(bm25_by_sid.get(sid, 0.0), 4),
            })

        logger.info(
            f"HybridSearch: sim={len(sim_by_sid)} | bm25={len(bm25_by_sid)} "
            f"| merged={len(all_sids)} | top_k={len(results)}"
        )
        return results

    # ── Location Filter Helper ────────────────────────────────────────

    @staticmethod
    def _service_matches_location(service_id: int, location: str, corpus: list[dict]) -> bool:
        """يتحقق إن الـ service مرتبط بالمحافظة المطلوبة."""
        for svc in corpus:
            if svc.get("id") == service_id:
                locs = svc.get("locations", [])
                locs_str = " ".join(locs) if isinstance(locs, list) else str(locs)
                return location in locs_str
        return False

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """تقسيم بسيط على المسافات بعد إزالة علامات الترقيم."""
        import re
        text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
        return [t for t in text.split() if len(t) > 1]

    @staticmethod
    def _service_to_text(svc: dict[str, Any]) -> str:
        docs = svc.get("documents", [])
        docs_str = " ".join(docs) if isinstance(docs, list) else str(docs)
        locs = svc.get("locations", [])
        locs_str = " ".join(locs) if isinstance(locs, list) else str(locs)
        fees = svc.get("fees", "")
        return (
            f"{svc.get('service_name', '')} "
            f"{svc.get('authority', '')} "
            f"{locs_str} "
            f"{docs_str} "
            f"{fees} "
            f"{svc.get('duration', '')} "
        )
