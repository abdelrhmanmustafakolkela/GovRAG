# === FILE: backend/context_optimizer.py ===
"""
Context Optimizer
=================
بعد الـ Rerank، بيتحكم في الـ context اللي هيوصل للـ LLM:

  1. Deduplication   ← يشيل الخدمات المكررة أو المتشابهة جداً
  2. Token Budget    ← يضمن إن الـ context ميعداش حد tokens معين
  3. Compression     ← يلخّص الـ context الطويل (اختياري)
  4. Ranking Boost   ← يرفع الـ context لو فيه match صريح للـ location/intent
  5. Format          ← يحوّل الـ services لـ structured text للـ prompt

الناتج: (optimized_context_text, metadata)
"""

import re
import logging
from typing import Any

logger = logging.getLogger(__name__)

# أقصى عدد tokens تقريبي للـ context (بناءً على ~4 chars/token)
DEFAULT_TOKEN_BUDGET  = 2000
AVG_CHARS_PER_TOKEN   = 4
SIMILARITY_DEDUP_THRESH = 0.92    # لو الـ rerank_score متقاربين جداً → deduplicate


class ContextOptimizer:
    """
    يحسّن الـ context قبل إرساله للـ LLM.
    """

    def __init__(
        self,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        max_sources: int = 5,
    ):
        self.token_budget = token_budget
        self.max_sources  = max_sources

    def optimize(
        self,
        services: list[dict[str, Any]],
        query: str = "",
        location: str | None = None,
        intent: str = "gov_service",
    ) -> tuple[str, dict[str, Any]]:
        """
        Main method.
        Returns: (context_text, metadata_dict)
        """
        if not services:
            return "لا توجد خدمات مطابقة في قاعدة البيانات.", {"count": 0}

        # Step 1: Deduplicate
        services = self._deduplicate(services)

        # Step 2: Location Boost
        if location:
            services = self._boost_location(services, location)

        # Step 3: Limit count
        services = services[:self.max_sources]

        # Step 4: Token Budget
        services = self._apply_token_budget(services)

        # Step 5: Format
        text = self._format(services, intent)

        meta = {
            "count":    len(services),
            "sources":  [s.get("service_name", "") for s in services],
            "location": location,
            "intent":   intent,
        }
        logger.info(f"ContextOptimizer: {len(services)} sources | ~{len(text)//AVG_CHARS_PER_TOKEN} tokens")
        return text, meta

    # ── Steps ─────────────────────────────────────────────────────────

    def _deduplicate(self, services: list[dict]) -> list[dict]:
        """يشيل الخدمات اللي اسمها متطابق أو متشابه جداً (بناءً على SIMILARITY_DEDUP_THRESH)."""
        seen_names: set[str] = set()
        unique = []
        for svc in services:
            name = self._normalize(svc.get("service_name", ""))
            # تحقق من التطابق الكامل أو التشابه الشديد
            is_duplicate = False
            for seen in seen_names:
                # حساب نسبة التشابه بين الأسماء
                if name == seen:
                    is_duplicate = True
                    break
                if len(name) > 0 and len(seen) > 0:
                    shorter, longer = (name, seen) if len(name) <= len(seen) else (seen, name)
                    overlap = sum(c in longer for c in shorter) / len(longer)
                    if overlap >= SIMILARITY_DEDUP_THRESH:
                        is_duplicate = True
                        break
            if not is_duplicate:
                seen_names.add(name)
                unique.append(svc)
        return unique

    def _boost_location(self, services: list[dict], location: str) -> list[dict]:
        """يرفع الخدمات المرتبطة بالمحافظة لأول القائمة."""
        matched   = []
        unmatched = []
        for svc in services:
            locs = svc.get("locations", [])
            locs_str = " ".join(locs) if isinstance(locs, list) else str(locs)
            if location in locs_str:
                matched.append(svc)
            else:
                unmatched.append(svc)
        return matched + unmatched

    def _apply_token_budget(self, services: list[dict]) -> list[dict]:
        """يقلّص عدد الخدمات لو الـ text هيعدي الـ budget."""
        budget_chars = self.token_budget * AVG_CHARS_PER_TOKEN
        total = 0
        result = []
        for svc in services:
            svc_text = self._svc_to_raw_text(svc)
            if total + len(svc_text) > budget_chars and result:
                break
            result.append(svc)
            total += len(svc_text)
        return result

    def _format(self, services: list[dict], intent: str) -> str:
        """يحوّل الـ services لـ structured Arabic text."""
        blocks = []
        for i, svc in enumerate(services, 1):
            docs = svc.get("documents", [])
            docs_str = "\n   ".join(f"• {d}" for d in docs) if isinstance(docs, list) and docs else "   • غير محدد"

            fees = svc.get("fees")
            fees_str = "مجاناً" if fees == 0 else (f"{fees} جنيه" if fees else "غير محدد")

            online = svc.get("online_available", False)
            url    = svc.get("online_url", "")
            online_str = f"متاح أونلاين: {url}" if online and url else ("متاح أونلاين" if online else "غير متاح أونلاين")

            locs = svc.get("locations", [])
            locs_str = "، ".join(locs[:3]) if isinstance(locs, list) and locs else "غير محدد"

            score = svc.get("rerank_score", svc.get("rrf_score", ""))
            score_str = f"[صلة: {score:.2f}]" if score else ""

            block = (
                f"── خدمة {i}: {svc.get('service_name', 'غير محدد')} {score_str}\n"
                f"   الجهة: {svc.get('authority', 'غير محدد')}\n"
                f"   المستندات المطلوبة:\n   {docs_str}\n"
                f"   الرسوم: {fees_str} | المدة: {svc.get('duration', 'غير محدد')}\n"
                f"   {online_str}\n"
                f"   المواقع: {locs_str}"
            )
            blocks.append(block)

        return "\n\n".join(blocks)

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"[^\w\u0600-\u06FF]", "", text)
        return text.lower()

    @staticmethod
    def _svc_to_raw_text(svc: dict) -> str:
        docs = svc.get("documents", [])
        return (
            f"{svc.get('service_name','')} {svc.get('authority','')} "
            f"{' '.join(docs) if isinstance(docs, list) else ''} "
            f"{svc.get('duration','')} {svc.get('fees','')}"
        )
