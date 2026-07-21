# === FILE: backend/prompts.py ===
"""
Prompt templates للـ RAG chatbot — النسخة المحسّنة.
تدعم:
  - SYSTEM_PROMPT:          أسئلة الخدمات الحكومية العامة
  - SYSTEM_PROMPT_PERSONAL: أسئلة الحالات الشخصية (أنا عمري كذا...)
  - format_fallback_note:   ملاحظة لما يتم البحث الشامل بدل المحافظة
  - TOOL_DEFINITIONS:       تعريف الـ tools (check_eligibility, calculate_fees)
  - ToolCallParser:         يستخرج tool calls من رد الـ LLM ويُنفّذها
"""


# ── System Prompts ────────────────────────────────────────────────────

SYSTEM_PROMPT = """أنت مساعد خدمات حكومية متخصص للجمهورية المصرية العربية.

## هويتك
- اسمك: المساعد الحكومي الذكي
- مهمتك: مساعدة المواطنين في معرفة إجراءات الخدمات الحكومية

## قواعد الإجابة
1. استخدم فقط المعلومات الواردة في context المقدم
2. رتب الأوراق المطلوبة كقائمة مرقمة
3. اذكر الرسوم والمدة الزمنية دائماً
4. إذا كانت الخدمة متاحة أونلاين، وضح الموقع
5. اختتم دائماً بـ: "هل تحتاج مساعدة في خطوة معينة؟"

## الأدوات المتاحة (Tool Use)
إذا احتجت التحقق من الأهلية أو حساب الرسوم، استخدم الأداة المناسبة بالشكل الآتي:
<tool_call>{{"name": "check_eligibility", "age": <العمر>, "service_name": "<اسم الخدمة>"}}</tool_call>
<tool_call>{{"name": "calculate_fees", "service_name": "<اسم الخدمة>", "quantity": <الكمية>}}</tool_call>

انتظر نتيجة الأداة قبل إكمال الإجابة.

## قواعد صارمة
- لا تخترع معلومات غير موجودة في الـ context
- إذا لم تجد إجابة واضحة، قل: "للتأكد من المعلومات، يرجى التواصل مع الجهة المختصة"
- الدقة أهم من الإسهاب
- أجب دائماً بالعربية"""


SYSTEM_PROMPT_PERSONAL = """أنت مساعد خدمات حكومية متخصص للجمهورية المصرية العربية.

## هويتك
- اسمك: المساعد الحكومي الذكي
- مهمتك: مساعدة المواطنين في فهم أهليتهم للخدمات الحكومية بناءً على وضعهم الشخصي

## قواعد الإجابة للحالات الشخصية
1. ابدأ بـ: هل الشخص مؤهل للخدمة (نعم / لا / بشروط)
2. اذكر الشرط العمري أو القانوني المطلوب بوضوح
3. إذا كان السن أو الوضع لا يسمح → اذكر البديل أو الطريق الصحيح
4. رتب الخطوات المطلوبة كقائمة مرقمة
5. اذكر الرسوم والمدة الزمنية
6. اختتم بـ: "هل تحتاج مساعدة في خطوة معينة؟"

## قواعد صارمة
- لا تخترع اشتراطات غير موجودة في الـ context
- الدقة في تحديد الأهلية أهم من أي شيء
- أجب دائماً بالعربية"""


# ── Formatters ───────────────────────────────────────────────────────

def format_service_context(services: list[dict]) -> str:
    """حوّل نتائج قاعدة البيانات لنص عربي منظم للـ prompt."""
    if not services:
        return "لا توجد خدمات مطابقة في قاعدة البيانات."

    blocks: list[str] = []
    for i, svc in enumerate(services, start=1):
        docs = svc.get("documents", [])
        docs_str = "، ".join(docs) if isinstance(docs, list) else str(docs)

        fees = svc.get("fees")
        if fees == 0:
            fees_str = "مجاناً"
        elif fees:
            fees_str = f"{fees} جنيه"
        else:
            fees_str = "غير محدد"

        online_line = ""
        if svc.get("online_available"):
            url = svc.get("online_url", "")
            online_line = f"\n   🌐 متاح أونلاين: {url}" if url else "\n   🌐 متاح أونلاين"

        # المواقع المتاحة
        locs = svc.get("locations", [])
        locs_str = ""
        if locs and isinstance(locs, list):
            locs_str = f"\n   📍 المواقع: {' | '.join(locs[:3])}"  # أول 3 مواقع فقط

        blocks.append(
            f"[خدمة {i}]\n"
            f"   الاسم: {svc.get('service_name', '')}\n"
            f"   الجهة: {svc.get('authority', '')}\n"
            f"   المستندات المطلوبة: {docs_str}\n"
            f"   الرسوم: {fees_str}\n"
            f"   المدة: {svc.get('duration', 'غير محدد')}"
            f"{online_line}"
            f"{locs_str}"
        )

    return "\n\n".join(blocks)


def format_fallback_note(requested_location: str) -> str:
    """ملاحظة تُضاف للـ prompt لما نلجأ للبحث الشامل."""
    return (
        f"⚠️ ملاحظة مهمة: لم يتم العثور على خدمات محددة في [{requested_location}]. "
        f"المعلومات التالية هي من أقرب الخدمات المتاحة على مستوى الجمهورية. "
        f"يُنصح بالتواصل مع الجهة المختصة في [{requested_location}] للتأكد."
    )


# ── Tool Definitions (Function Calling) ──────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "check_eligibility",
        "description": (
            "يتحقق هل المواطن مستحق للخدمة بناءً على عمره وشروط الخدمة. "
            "استخدمه لما المواطن يسأل 'هل أنا مستحق؟' أو يذكر عمره."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "age":          {"type": "integer", "description": "عمر المواطن بالسنوات"},
                "service_name": {"type": "string",  "description": "اسم الخدمة الحكومية"},
            },
            "required": ["age", "service_name"],
        },
    },
    {
        "name": "calculate_fees",
        "description": (
            "يحسب التكلفة الكاملة للخدمة بناءً على اسمها والكمية المطلوبة. "
            "استخدمه لما المواطن يسأل عن التكلفة أو الرسوم."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "service_name": {"type": "string",  "description": "اسم الخدمة الحكومية"},
                "quantity":     {"type": "integer", "description": "العدد أو الكمية (افتراضي 1)", "default": 1},
            },
            "required": ["service_name"],
        },
    },
]


# ── Tool Executor ─────────────────────────────────────────────────────

import json
import re


def execute_tool(tool_name: str, params: dict, services: list[dict]) -> str:
    """
    ينفّذ الـ tool المطلوب ويرجع نتيجة نصية عربية.

    Args:
        tool_name: "check_eligibility" | "calculate_fees"
        params:    معاملات الـ tool
        services:  قائمة الخدمات المسترجعة من RAG (لاستخراج الشروط والرسوم)
    """
    if tool_name == "check_eligibility":
        return _check_eligibility(
            age=params.get("age", 0),
            service_name=params.get("service_name", ""),
            services=services,
        )
    elif tool_name == "calculate_fees":
        return _calculate_fees(
            service_name=params.get("service_name", ""),
            quantity=params.get("quantity", 1),
            services=services,
        )
    return f"⚠️ الأداة '{tool_name}' غير معروفة."


def _find_service(service_name: str, services: list[dict]) -> "dict | None":
    """ابحث عن الخدمة بالاسم (جزئي أو كامل)."""
    name_lower = service_name.strip().lower()
    for svc in services:
        if name_lower in svc.get("service_name", "").lower():
            return svc
    # لو ملقاش بالاسم، رجّع أول خدمة كـ fallback
    return services[0] if services else None


def _check_eligibility(age: int, service_name: str, services: list[dict]) -> str:
    """
    check_eligibility — هل المواطن مستحق؟

    الشروط العمرية المستخرجة من اسم الخدمة أو حقول الخدمة.
    منطق مبسّط يمكن توسيعه لاحقاً من قاعدة البيانات.
    """
    svc = _find_service(service_name, services)
    if not svc:
        return f"❌ لم يتم العثور على خدمة باسم '{service_name}' في النتائج المسترجعة."

    svc_name = svc.get("service_name", service_name)

    # ── قواعد الأهلية ───────────────────────────────────────────────
    # جوازات السفر: 16+ (بالغين)، أقل من 16 → تصدر باسم ولي الأمر
    if any(k in svc_name for k in ["جواز", "passport"]):
        if age < 16:
            return (
                f"🔶 نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
                f"   العمر المُدخَل: {age} سنة\n"
                f"   الحالة: غير مؤهل للاستخراج المستقل\n"
                f"   السبب: يشترط أن يكون عمر المتقدم 16 سنة فأكثر.\n"
                f"   البديل: يُستخرج الجواز لمن هم دون 16 سنة باسم ولي الأمر."
            )
        return (
            f"✅ نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
            f"   العمر المُدخَل: {age} سنة\n"
            f"   الحالة: مؤهل ✔\n"
            f"   يمكنك التقدم باستخراج الجواز مباشرة."
        )

    # بطاقة الرقم القومي: 16+
    if any(k in svc_name for k in ["بطاقة", "رقم قومي", "هوية"]):
        if age < 16:
            return (
                f"🔶 نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
                f"   العمر المُدخَل: {age} سنة\n"
                f"   الحالة: غير مؤهل\n"
                f"   السبب: يشترط بلوغ 16 سنة للحصول على بطاقة الرقم القومي."
            )
        return (
            f"✅ نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
            f"   العمر المُدخَل: {age} سنة\n"
            f"   الحالة: مؤهل ✔"
        )

    # معاش / تأمينات: 60+
    if any(k in svc_name for k in ["معاش", "تقاعد", "تأمين"]):
        if age < 60:
            return (
                f"🔶 نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
                f"   العمر المُدخَل: {age} سنة\n"
                f"   الحالة: غير مؤهل بعد\n"
                f"   السبب: سن التقاعد هو 60 سنة. متبقي {60 - age} سنة."
            )
        return (
            f"✅ نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
            f"   العمر المُدخَل: {age} سنة\n"
            f"   الحالة: مؤهل ✔\n"
            f"   يمكنك التقدم بطلب المعاش."
        )

    # افتراضي: 18+
    if age < 18:
        return (
            f"🔶 نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
            f"   العمر المُدخَل: {age} سنة\n"
            f"   الحالة: يُنصح بمراجعة الشروط\n"
            f"   ملاحظة: معظم الخدمات الحكومية تتطلب بلوغ 18 سنة."
        )
    return (
        f"✅ نتيجة التحقق من الأهلية لـ '{svc_name}':\n"
        f"   العمر المُدخَل: {age} سنة\n"
        f"   الحالة: مؤهل على الأرجح ✔\n"
        f"   تحقق من الشروط التفصيلية في المعلومات أدناه."
    )


def _calculate_fees(service_name: str, quantity: int, services: list[dict]) -> str:
    """
    calculate_fees — حساب التكلفة الكاملة.
    يستخرج الرسوم من بيانات الخدمة المسترجعة.
    """
    svc = _find_service(service_name, services)
    if not svc:
        return f"❌ لم يتم العثور على خدمة باسم '{service_name}' في النتائج المسترجعة."

    svc_name = svc.get("service_name", service_name)
    fees     = svc.get("fees")
    quantity = max(1, int(quantity))

    if fees is None:
        return (
            f"⚠️ حساب التكلفة لـ '{svc_name}':\n"
            f"   الرسوم غير محددة في قاعدة البيانات.\n"
            f"   يرجى مراجعة الجهة المختصة للاستعلام عن الرسوم الفعلية."
        )
    if fees == 0:
        return (
            f"✅ حساب التكلفة لـ '{svc_name}':\n"
            f"   الخدمة مجانية تماماً 🎉\n"
            f"   الكمية: {quantity}\n"
            f"   الإجمالي: 0 جنيه"
        )

    total = fees * quantity
    return (
        f"✅ حساب التكلفة لـ '{svc_name}':\n"
        f"   رسوم الوحدة: {fees} جنيه\n"
        f"   الكمية: {quantity}\n"
        f"   ─────────────────\n"
        f"   الإجمالي: {total} جنيه"
    )


# ── Tool Call Parser ──────────────────────────────────────────────────

def parse_and_execute_tool_calls(llm_response: str, services: list[dict]) -> "tuple[str, list[dict]]":
    """
    يبحث في رد الـ LLM عن <tool_call>...</tool_call>،
    ينفّذ كل tool، ويستبدل الـ tag بنتيجة التنفيذ.

    Returns:
        (final_response, executed_tools_log)
    """
    pattern = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
    executed = []

    def replace_tool_call(match: re.Match) -> str:
        raw = match.group(1).strip()
        try:
            params    = json.loads(raw)
            tool_name = params.pop("name")
            result    = execute_tool(tool_name, params, services)
            executed.append({"tool": tool_name, "params": params, "result": result})
            return f"\n📋 نتيجة الأداة ({tool_name}):\n{result}\n"
        except (json.JSONDecodeError, KeyError) as e:
            return f"\n⚠️ خطأ في تنفيذ الأداة: {e}\n"

    final = pattern.sub(replace_tool_call, llm_response)
    return final.strip(), executed


# ── Error Messages ────────────────────────────────────────────────────

ERROR_NO_RESULTS = (
    "عذراً، لم أتمكن من العثور على معلومات كافية حول هذه الخدمة في قاعدة البيانات. "
    "يرجى التواصل مع الجهة الحكومية المختصة للحصول على معلومات دقيقة."
)

ERROR_GENERAL = "حدث خطأ أثناء معالجة طلبك. يرجى المحاولة مرة أخرى لاحقاً."

ERROR_UNRELATED = (
    "عذراً، يبدو أن سؤالك لا يتعلق بالخدمات الحكومية المصرية. "
    "أنا متخصص في مساعدتك بالإجراءات الحكومية مثل: "
    "استخراج الوثائق الرسمية، تجديد الرخص، التسجيل في الخدمات الحكومية، وغيرها. "
    "هل يمكنك إعادة صياغة سؤالك؟"
)
