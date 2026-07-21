# === FILE: backend/reranker.py ===
"""
Re-Ranker
=========
يُعيد ترتيب نتائج الـ Hybrid Search بدقة أعلى.

الاستراتيجيات:
  1. CrossEncoder  (الأفضل)  — نموذج cross-encoder يقيّم كل (query, doc) معاً
  2. LLMReranker             — يطلب من الـ LLM تقييم الصلة (fallback)
  3. ScoreReranker           — يستخدم الـ scores الموجودة (بدون نموذج إضافي)

الـ default: CrossEncoder مع fallback لـ ScoreReranker لو النموذج مش موجود.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # صغير وسريع


# ══════════════════════════════════════════════════════════════════════
#  Cross-Encoder Reranker
# ══════════════════════════════════════════════════════════════════════

class CrossEncoderReranker:
    """
    يستخدم sentence-transformers CrossEncoder.
    يقيّم كل (query, passage) pair معاً → score صح مش cosine تقريبي.
    """

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL):
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(model_name)
            logger.info(f"CrossEncoderReranker loaded: {model_name}")
            self._available = True
        except Exception as e:
            logger.warning(f"CrossEncoder not available: {e} — will use ScoreReranker")
            self._available = False

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        candidates: list of service dicts مع حقل 'combined_text' أو 'service_name'
        Returns: candidates مرتبة من الأعلى للأدنى صلة، مع حقل 'rerank_score'
        """
        if not candidates:
            return []

        if not self._available:
            return ScoreReranker().rerank(query, candidates, top_k)

        passages = [self._candidate_to_text(c) for c in candidates]
        pairs = [(query, p) for p in passages]

        scores = self._model.predict(pairs)

        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = round(float(score), 4)

        ranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _candidate_to_text(c: dict[str, Any]) -> str:
        """يحوّل service dict لنص للـ cross-encoder."""
        docs = c.get("documents", [])
        docs_str = "، ".join(docs) if isinstance(docs, list) else str(docs)
        return (
            f"{c.get('service_name', '')} — {c.get('authority', '')}. "
            f"المستندات: {docs_str}. "
            f"الرسوم: {c.get('fees', 'غير محدد')} جنيه. "
            f"المدة: {c.get('duration', 'غير محدد')}."
        )


# ══════════════════════════════════════════════════════════════════════
#  LLM Reranker (Fallback)
# ══════════════════════════════════════════════════════════════════════

class LLMReranker:
    """
    يطلب من الـ LLM ترتيب النتائج حسب الصلة بالسؤال.
    بطيء نسبياً — استخدمه فقط لو CrossEncoder مش متاح.
    """

    PROMPT_TMPL = """أنت خبير خدمات حكومية. لديك سؤال ومجموعة خدمات.
رتّب الخدمات من الأكثر صلة للأقل. أجب بأرقام فقط مفصولة بفاصلة.
مثال: 3,1,4,2

السؤال: {query}

الخدمات:
{services_list}

الترتيب (أرقام فقط):"""

    def __init__(self, llm):
        self.llm = llm

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if len(candidates) == 1:
            candidates[0]["rerank_score"] = 1.0
            return candidates

        services_list = "\n".join(
            f"{i+1}. {c.get('service_name','?')} — {c.get('authority','?')}"
            for i, c in enumerate(candidates)
        )
        prompt = self.PROMPT_TMPL.format(query=query, services_list=services_list)

        try:
            response = self.llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            # parse "3,1,4,2"
            import re
            nums = re.findall(r"\d+", text)
            order = [int(n) - 1 for n in nums if 0 < int(n) <= len(candidates)]
            # إضافة العناصر غير المذكورة
            mentioned = set(order)
            for i in range(len(candidates)):
                if i not in mentioned:
                    order.append(i)

            for rank, idx in enumerate(order):
                candidates[idx]["rerank_score"] = round(1.0 - rank * 0.1, 4)

            ranked = [candidates[i] for i in order if i < len(candidates)]
            return ranked[:top_k]

        except Exception as e:
            logger.warning(f"LLMReranker failed: {e}")
            return ScoreReranker().rerank(query, candidates, top_k)


# ══════════════════════════════════════════════════════════════════════
#  Score Reranker (No-model fallback)
# ══════════════════════════════════════════════════════════════════════

class ScoreReranker:
    """
    يرتّب بناءً على الـ scores الموجودة (rrf_score + similarity_score).
    لا يحتاج نموذج إضافي.
    """

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        for c in candidates:
            rrf = c.get("rrf_score", 0.0)
            sim = c.get("similarity_score", 0.0)
            c["rerank_score"] = round(rrf * 0.5 + sim * 0.5, 4)
        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]


# ══════════════════════════════════════════════════════════════════════
#  Reranker Facade
# ══════════════════════════════════════════════════════════════════════

class Reranker:
    """
    يختار الـ strategy التلقائية:
      CrossEncoder → LLMReranker → ScoreReranker
    """

    def __init__(self, llm=None):
        self._cross = CrossEncoderReranker()
        self._llm   = LLMReranker(llm) if llm else None
        self._score = ScoreReranker()

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if self._cross._available:
            return self._cross.rerank(query, candidates, top_k)
        if self._llm:
            return self._llm.rerank(query, candidates, top_k)
        return self._score.rerank(query, candidates, top_k)
