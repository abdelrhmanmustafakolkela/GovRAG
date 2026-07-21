# === FILE: backend/query_understanding.py ===
"""
Sequential Chain لفهم سؤال المستخدم قبل ما يروح لـ RAG.

الـ Chain مكوّنة من 3 مراحل:
  Step 1 — INTENT DETECTION:   إيه نوع السؤال؟ (خدمة حكومية / شخصي / عام / غير مرتبط)
  Step 2 — ENTITY EXTRACTION:  فين المنطقة/المحافظة؟ وهل ذُكرت دولة؟ وإيه السن لو مذكور؟
  Step 3 — QUERY REFINEMENT:   صياغة السؤال بشكل أوضح للـ RAG (rewrite)

النتيجة: QueryContext object بيحتوي على كل المعلومات المستخلصة.
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

# ── القائمة الكاملة للمحافظات المصرية ────────────────────────────────
EGYPTIAN_GOVERNORATES = [
    "القاهرة", "الجيزة", "الإسكندرية", "الشرقية", "الدقهلية",
    "البحيرة", "المنوفية", "الغربية", "القليوبية", "الفيوم",
    "بني سويف", "المنيا", "أسيوط", "سوهاج", "قنا",
    "الأقصر", "أسوان", "البحر الأحمر", "الوادي الجديد", "مطروح",
    "شمال سيناء", "جنوب سيناء", "بورسعيد", "الإسماعيلية", "السويس",
    "كفر الشيخ", "دمياط", "رشيد", "طنطا", "الزقازيق",
    # أسماء شائعة للمدن الكبيرة
    "القاهره", "اسكندرية", "اسيوط", "المنصورة", "طنطا", "الزقازيق",
    "بورسعيد", "السويس", "الاسماعيلية", "شبرا", "حلوان",
]

# مرادفات لمصر كلها
EGYPT_KEYWORDS = ["مصر", "جمهورية", "مصر العربية", "كل مصر", "أي مكان", "اي مكان"]

# أنواع النوايا
INTENT_TYPES = {
    "gov_service":   "سؤال عن خدمة حكومية أو إجراء رسمي",
    "personal_case": "سؤال شخصي بيصف حالة معينة (عمر، وضع قانوني...)",
    "general_info":  "سؤال استعلامي عام عن معلومات",
    "unrelated":     "سؤال غير مرتبط بالخدمات الحكومية",
}


# ── بنية النتيجة ─────────────────────────────────────────────────────
@dataclass
class QueryContext:
    """كل المعلومات المستخلصة من سؤال المستخدم."""
    original_question: str          # السؤال الأصلي بدون تعديل
    refined_question:  str          # السؤال بعد إعادة الصياغة للـ RAG
    intent:            str          = "gov_service"   # نوع النية
    location:          str | None   = None            # المحافظة لو متحددة
    country_scope:     str          = "egypt"         # egypt / other
    user_age:          int | None   = None            # السن لو مذكور
    is_eligible_query: bool         = True            # هل السؤال مناسب للـ RAG؟
    filter_needed:     bool         = False           # هل في فلتر محدد?
    extra_context:     dict         = field(default_factory=dict)
    raw_step1:         str          = ""
    raw_step2:         str          = ""
    raw_step3:         str          = ""


# ── الـ prompts الخاصة بكل step ──────────────────────────────────────

STEP1_INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """أنت نظام تصنيف أسئلة للخدمات الحكومية المصرية.
مهمتك: تحديد نوع السؤال بدقة.

أنواع الأسئلة المتاحة:
- gov_service:   سؤال عن خدمة حكومية أو إجراء رسمي (جواز، بطاقة، رخصة، شهادة...)
- personal_case: سؤال شخصي يصف حالة معينة (أنا عمري كذا، أنا متزوج، أنا طالب...)  
- general_info:  سؤال استعلامي عام عن معلومات حكومية
- unrelated:     سؤال لا علاقة له بالخدمات الحكومية

رد بـ JSON فقط بالصيغة التالية (بدون أي كلام إضافي):
{{"intent": "gov_service", "confidence": 0.95, "reason": "سبب التصنيف"}}"""),
    ("human", "السؤال: {question}"),
])

STEP2_ENTITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """أنت نظام استخراج معلومات من الأسئلة العربية.
استخرج من السؤال:
1. المحافظة/المنطقة لو مذكورة (location)
2. هل السؤال لكل مصر أم لمحافظة معينة (country_scope: egypt أو specific)
3. السن لو مذكور (user_age: رقم أو null)
4. أي معلومات إضافية مهمة (extra: dict)

المحافظات المصرية: القاهرة، الجيزة، الإسكندرية، الشرقية، الدقهلية، البحيرة، المنوفية، الغربية، القليوبية، الفيوم، بني سويف، المنيا، أسيوط، سوهاج، قنا، الأقصر، أسوان، البحر الأحمر، الوادي الجديد، مطروح، شمال سيناء، جنوب سيناء، بورسعيد، الإسماعيلية، السويس، كفر الشيخ، دمياط.

رد بـ JSON فقط (بدون أي كلام إضافي):
{{"location": null, "country_scope": "egypt", "user_age": null, "extra": {{}}}}"""),
    ("human", "السؤال: {question}\nنوع السؤال: {intent}"),
])

STEP3_REFINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """أنت متخصص في صياغة أسئلة بحث دقيقة للخدمات الحكومية المصرية.

مهمتك: أعد صياغة سؤال المستخدم ليكون أوضح وأكثر دقة للبحث في قاعدة بيانات الخدمات الحكومية.

قواعد:
- حوّل الأسئلة الشخصية لأسئلة عن الخدمة المطلوبة (مثال: "أنا عمري 20 سنة، ينفع أستخرج جواز؟" → "شروط استخراج جواز السفر للشباب ومتطلباته")
- أزل التفاصيل الشخصية غير الضرورية
- ركّز على الخدمة الحكومية المطلوبة
- رد بجملة بحث واحدة واضحة بالعربية فقط (بدون أي مقدمة أو تفسير)"""),
    ("human", """السؤال الأصلي: {question}
نوع السؤال: {intent}
المحافظة: {location}
السن: {user_age}

اكتب جملة البحث المحسّنة:"""),
])


# ── الـ Chain الرئيسية ───────────────────────────────────────────────
class QueryUnderstandingChain:
    """
    Sequential Chain لفهم وتحليل سؤال المستخدم.
    
    خطوات التنفيذ:
    1. تحديد نوع السؤال (Intent Detection)
    2. استخراج الكيانات (Entity Extraction)  
    3. إعادة صياغة السؤال للـ RAG (Query Refinement)
    """

    def __init__(
        self,
        model:           str = "llama3.2",
        ollama_base_url: str = "http://localhost:11434",
        temperature:     float = 0.0,
    ):
        self.model_name = model

        # LLM سريع للتصنيف — temperature=0 للدقة
        llm = ChatOllama(
            model=model,
            base_url=ollama_base_url,
            temperature=temperature,
        )

        parser = StrOutputParser()

        # ── بناء الـ 3 steps ──────────────────────────────────────
        self.step1_chain = STEP1_INTENT_PROMPT | llm | parser
        self.step2_chain = STEP2_ENTITY_PROMPT | llm | parser
        self.step3_chain = STEP3_REFINE_PROMPT | llm | parser

        logger.info(f"QueryUnderstandingChain ready — model={model}")

    # ── Helpers ──────────────────────────────────────────────────────

    def _parse_json_safe(self, text: str) -> dict:
        """استخرج JSON من نص حتى لو فيه كلام زيادة."""
        text = text.strip()
        # حاول تجيب أول JSON block
        match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        # fallback — رجّع dict فاضي
        logger.warning(f"فشل في parse JSON: {text[:100]}")
        return {}

    def _detect_location_regex(self, question: str) -> str | None:
        """فلتر regex كـ backup لو الـ LLM فشل في استخراج المحافظة."""
        for gov in EGYPTIAN_GOVERNORATES:
            if gov in question:
                # normalize
                return gov.replace("القاهره", "القاهرة").replace("اسكندرية", "الإسكندرية").replace("اسيوط", "أسيوط")
        return None

    def _detect_egypt_scope(self, question: str) -> bool:
        """هل السؤال لكل مصر؟"""
        return any(kw in question for kw in EGYPT_KEYWORDS)

    def _extract_age_regex(self, question: str) -> int | None:
        """استخرج السن من النص بـ regex."""
        patterns = [
            r"عمري\s+(\d+)",
            r"عندي\s+(\d+)\s+سنة",
            r"(\d+)\s+سنة",
            r"عمره\s+(\d+)",
        ]
        for pat in patterns:
            m = re.search(pat, question)
            if m:
                age = int(m.group(1))
                if 1 < age < 120:   # تحقق معقول
                    return age
        return None

    # ── التنفيذ الرئيسي ───────────────────────────────────────────────

    def run(self, question: str) -> QueryContext:
        """
        نفّذ الـ Sequential Chain الكاملة وارجع QueryContext.
        
        لو الـ LLM فشل في أي step، يستخدم fallback regex ويكمّل.
        """
        ctx = QueryContext(
            original_question=question,
            refined_question=question,  # default = original
        )

        # ══ Step 1: Intent Detection ══════════════════════════════════
        try:
            raw1 = self.step1_chain.invoke({"question": question})
            ctx.raw_step1 = raw1
            data1 = self._parse_json_safe(raw1)
            ctx.intent = data1.get("intent", "gov_service")
            logger.info(f"[Step1] intent={ctx.intent} | q='{question[:50]}'")
        except Exception as e:
            logger.warning(f"[Step1] فشل LLM: {e} — استخدام fallback")
            ctx.intent = "gov_service"

        # لو السؤال مش مرتبط بالخدمات الحكومية خالص
        if ctx.intent == "unrelated":
            ctx.is_eligible_query = False
            ctx.refined_question = question
            logger.info("[Step1] سؤال غير مرتبط — تجاهل RAG")
            return ctx

        # ══ Step 2: Entity Extraction ══════════════════════════════════
        try:
            raw2 = self.step2_chain.invoke({
                "question": question,
                "intent":   ctx.intent,
            })
            ctx.raw_step2 = raw2
            data2 = self._parse_json_safe(raw2)

            # المحافظة
            llm_location = data2.get("location")
            if llm_location and llm_location != "null" and isinstance(llm_location, str):
                ctx.location = llm_location
            else:
                ctx.location = self._detect_location_regex(question)

            # نطاق الدولة
            scope = data2.get("country_scope", "egypt")
            if self._detect_egypt_scope(question) or scope == "egypt":
                ctx.country_scope = "egypt"
                ctx.location = None  # مصر كلها = بدون فلتر محافظة
            else:
                ctx.country_scope = scope

            # السن
            llm_age = data2.get("user_age")
            if isinstance(llm_age, int) and 1 < llm_age < 120:
                ctx.user_age = llm_age
            else:
                ctx.user_age = self._extract_age_regex(question)

            ctx.extra_context = data2.get("extra", {}) or {}
            ctx.filter_needed = ctx.location is not None

            logger.info(
                f"[Step2] location={ctx.location} | scope={ctx.country_scope} | age={ctx.user_age}"
            )
        except Exception as e:
            logger.warning(f"[Step2] فشل LLM: {e} — استخدام regex fallback")
            ctx.location  = self._detect_location_regex(question)
            ctx.user_age  = self._extract_age_regex(question)
            ctx.filter_needed = ctx.location is not None

        # ══ Step 3: Query Refinement ══════════════════════════════════
        try:
            raw3 = self.step3_chain.invoke({
                "question": question,
                "intent":   ctx.intent,
                "location": ctx.location or "غير محدد",
                "user_age": str(ctx.user_age) if ctx.user_age else "غير مذكور",
            })
            ctx.raw_step3 = raw3
            # نظّف الـ output
            refined = raw3.strip().strip('"').strip("'").strip()
            if len(refined) > 10:
                ctx.refined_question = refined
            logger.info(f"[Step3] refined='{ctx.refined_question[:80]}'")
        except Exception as e:
            logger.warning(f"[Step3] فشل LLM: {e} — استخدام السؤال الأصلي")
            ctx.refined_question = question

        return ctx


# ── Fallback بدون LLM (Regex-only mode) ──────────────────────────────
class SimpleQueryUnderstanding:
    """
    نسخة خفيفة تعمل بـ Regex فقط بدون LLM.
    تُستخدم كـ fallback لو Ollama مش شغال.
    """

    def run(self, question: str) -> QueryContext:
        ctx = QueryContext(
            original_question=question,
            refined_question=question,
        )

        # اكتشاف المحافظة
        ctx.location = self._detect_location(question)

        # مصر كلها؟
        if any(kw in question for kw in EGYPT_KEYWORDS):
            ctx.location = None
            ctx.country_scope = "egypt"

        # السن
        ctx.user_age = self._detect_age(question)

        # النية (بسيطة)
        gov_keywords = [
            "جواز", "بطاقة", "رخصة", "شهادة", "تجديد", "استخراج",
            "توثيق", "تسجيل", "ضريبة", "قيد", "أحوال", "مرور",
            "صحة", "تعليم", "معاش", "تأمين",
        ]
        if any(kw in question for kw in gov_keywords):
            ctx.intent = "gov_service"
        else:
            ctx.intent = "general_info"

        ctx.filter_needed = ctx.location is not None
        ctx.is_eligible_query = True

        logger.info(
            f"[SimpleQU] intent={ctx.intent} | location={ctx.location} | age={ctx.user_age}"
        )
        return ctx

    @staticmethod
    def _detect_location(question: str) -> str | None:
        for gov in EGYPTIAN_GOVERNORATES:
            if gov in question:
                return gov
        return None

    @staticmethod
    def _detect_age(question: str) -> int | None:
        m = re.search(r"عمري\s+(\d+)|عندي\s+(\d+)\s+سنة|(\d+)\s+سنة", question)
        if m:
            age = int(next(g for g in m.groups() if g))
            return age if 1 < age < 120 else None
        return None
