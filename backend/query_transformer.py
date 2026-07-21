# === FILE: backend/query_transformer.py ===
"""
Query Transformer
=================
يعمل بعد الـ Encoder (embedding) لتحسين جودة البحث.

التحويلات المدعومة:
  1. HyDE  (Hypothetical Document Embedding)
     - يطلب من الـ LLM كتابة إجابة افتراضية للسؤال
     - يعمل embed على الإجابة بدل السؤال → جودة أعلى في الـ similarity
  2. Multi-Query
     - يولّد 3 صياغات مختلفة للسؤال
     - يعمل embed على كل منها ويأخذ متوسط الـ vectors
  3. Step-Back Prompting
     - يحوّل السؤال الضيق لسؤال أعمق (general)
     - مفيد للأسئلة الشخصية جداً

الـ default strategy يُختار تلقائياً حسب intent من الـ QueryContext.
"""

import logging
import numpy as np
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

# ── Prompts ──────────────────────────────────────────────────────────

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """أنت خبير خدمات حكومية مصرية.
اكتب وثيقة افتراضية موجزة (3-5 جمل) تُجيب على السؤال التالي كأنها مقتطف من دليل رسمي.
لا تقل "لا أعرف" — اكتب أفضل إجابة ممكنة حتى لو تخمين منطقي.
أجب بالعربية فقط، بدون مقدمة."""),
    ("human", "{question}"),
])

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """أنت مساعد بحث متخصص في الخدمات الحكومية المصرية.
أعد صياغة السؤال التالي بـ 3 طرق مختلفة لتحسين نتائج البحث.
- استخدم مصطلحات مختلفة
- غيّر الزاوية (سؤال مباشر / وصف إجراء / اسم الوثيقة)
أجب بـ 3 أسطر فقط، كل سطر صياغة واحدة، بدون أرقام أو نقاط."""),
    ("human", "السؤال الأصلي: {question}"),
])

STEP_BACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """حوّل السؤال الشخصي التالي لسؤال عام عن الخدمة الحكومية المقابلة.
مثال: "أنا عمري 17 سنة وعايز جواز سفر" → "ما هي شروط استخراج جواز السفر للقاصرين؟"
أجب بسطر واحد فقط."""),
    ("human", "{question}"),
])


class QueryTransformer:
    """
    يحوّل السؤال + embedding لـ vector أفضل للبحث.
    """

    def __init__(
        self,
        embedder,
        model: str = "llama3.2",
        ollama_base_url: str = "http://localhost:11434",
    ):
        self.embedder = embedder
        self.llm = ChatOllama(
            model=model,
            base_url=ollama_base_url,
            temperature=0.2,
        )
        self.hyde_chain       = HYDE_PROMPT       | self.llm | StrOutputParser()
        self.multi_query_chain = MULTI_QUERY_PROMPT | self.llm | StrOutputParser()
        self.step_back_chain  = STEP_BACK_PROMPT  | self.llm | StrOutputParser()
        logger.info(f"QueryTransformer ready — model={model}")

    # ── Public interface ──────────────────────────────────────────────

    def transform(
        self,
        question: str,
        intent: str = "gov_service",
        strategy: str = "auto",
    ) -> tuple[list[float], str]:
        """
        يرجع: (transformed_embedding, strategy_used)
        """
        if strategy == "auto":
            strategy = self._pick_strategy(intent)

        try:
            if strategy == "hyde":
                return self._hyde(question), "hyde"
            elif strategy == "multi_query":
                return self._multi_query(question), "multi_query"
            elif strategy == "step_back":
                return self._step_back(question), "step_back"
            else:
                return self.embedder.encode(question), "direct"
        except Exception as e:
            logger.warning(f"QueryTransformer [{strategy}] failed: {e} — fallback to direct")
            return self.embedder.encode(question), "direct_fallback"

    # ── Strategies ────────────────────────────────────────────────────

    def _hyde(self, question: str) -> list[float]:
        """HyDE: embed الإجابة الافتراضية بدل السؤال."""
        hypo_doc = self.hyde_chain.invoke({"question": question})
        logger.debug(f"HyDE doc (truncated): {hypo_doc[:80]}")
        return self.embedder.encode(hypo_doc)

    def _multi_query(self, question: str) -> list[float]:
        """Multi-Query: متوسط embeddings لـ 3 صياغات."""
        raw = self.multi_query_chain.invoke({"question": question})
        queries = [q.strip() for q in raw.strip().splitlines() if q.strip()]
        if not queries:
            queries = [question]
        queries = queries[:3]
        queries.append(question)  # أضف الأصلي دائماً
        vecs = [np.array(self.embedder.encode(q), dtype=np.float32) for q in queries]
        mean_vec = np.mean(vecs, axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec /= norm
        logger.debug(f"MultiQuery averaged {len(vecs)} vectors.")
        return mean_vec.tolist()

    def _step_back(self, question: str) -> list[float]:
        """Step-Back: حوّل السؤال الشخصي لسؤال عام."""
        general = self.step_back_chain.invoke({"question": question})
        general = general.strip() or question
        logger.debug(f"StepBack: '{question}' → '{general}'")
        # متوسط الأصلي + العام
        v1 = np.array(self.embedder.encode(question), dtype=np.float32)
        v2 = np.array(self.embedder.encode(general), dtype=np.float32)
        mean = (v1 + v2) / 2
        norm = np.linalg.norm(mean)
        if norm > 0:
            mean /= norm
        return mean.tolist()

    # ── Strategy selector ─────────────────────────────────────────────

    @staticmethod
    def _pick_strategy(intent: str) -> str:
        mapping = {
            "gov_service":   "hyde",
            "personal_case": "step_back",
            "general_info":  "multi_query",
            "unrelated":     "direct",
        }
        return mapping.get(intent, "hyde")
