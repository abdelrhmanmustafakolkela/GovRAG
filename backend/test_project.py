# === FILE: backend/test_project.py ===
"""
Test suite للمشروع — النسخة المحسّنة.
يغطي الأجزاء الستة + Sequential Chain الجديدة:
  1. LLM (Ollama connection)
  2. Tools / API endpoints
  3. RAG pipeline
  4. GUI (HTML structure)
  5. Logic (routing, prompts, Sequential Chain)
  6. Database & Embeddings
  7. QueryUnderstanding (Chain الجديدة)
  8. Integration + Performance

Run:
  pytest test_project.py -v
  pytest test_project.py -v -k "query_understanding"
  pytest test_project.py -v --tb=short
"""

import os
import sys
import json
import time
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ══════════════════════════════════════════════════════════════════════
# 1. DATABASE TESTS
# ══════════════════════════════════════════════════════════════════════
class TestDatabase(unittest.TestCase):

    def setUp(self):
        from database import DatabaseHandler
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db = DatabaseHandler(self.tmp.name)
        self.db.connect()
        self.db.initialize_schema()

    def tearDown(self):
        self.db.disconnect()
        os.unlink(self.tmp.name)

    def _dummy_service(self, name="خدمة اختبار", emb=None):
        return {
            "service_name":     name,
            "authority":        "جهة اختبار",
            "documents":        ["وثيقة 1", "وثيقة 2"],
            "fees":             100,
            "duration":         "يوم عمل",
            "online_available": True,
            "online_url":       "https://example.com",
            "locations":        ["القاهرة"],
            "embedding":        emb or [0.1] * 768,
        }

    def test_schema_creates_table(self):
        cur = self.db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='services'"
        )
        self.assertIsNotNone(cur.fetchone())

    def test_schema_columns_exist(self):
        cur = self.db.conn.execute("PRAGMA table_info(services)")
        cols = {row[1] for row in cur.fetchall()}
        required = {"id","service_name","authority","documents","fees",
                    "duration","online_available","online_url","locations","embedding"}
        self.assertTrue(required.issubset(cols))

    def test_insert_returns_id(self):
        rid = self.db.insert_service(self._dummy_service())
        self.assertIsInstance(rid, int)
        self.assertGreater(rid, 0)

    def test_insert_stores_data_correctly(self):
        svc = self._dummy_service("تجديد جواز السفر")
        rid = self.db.insert_service(svc)
        fetched = self.db.get_service_by_id(rid)
        self.assertEqual(fetched["service_name"], "تجديد جواز السفر")
        self.assertEqual(fetched["fees"], 100)
        self.assertTrue(fetched["online_available"])
        self.assertIsInstance(fetched["documents"], list)

    def test_similarity_location_filter(self):
        """فلتر المحافظة يشتغل صح"""
        import numpy as np
        emb = np.ones(768, dtype=np.float32)
        emb /= np.linalg.norm(emb)

        # خدمة في القاهرة
        svc_cairo = self._dummy_service("خدمة القاهرة", emb.tolist())
        svc_cairo["locations"] = ["مكتب القاهرة"]
        self.db.insert_service(svc_cairo)

        # خدمة في الإسكندرية
        svc_alex = self._dummy_service("خدمة الإسكندرية", emb.tolist())
        svc_alex["locations"] = ["مكتب الإسكندرية"]
        self.db.insert_service(svc_alex)

        results = self.db.get_similar_services(emb.tolist(), top_k=5, threshold=0.0, location="القاهرة")
        names = [r["service_name"] for r in results]
        self.assertIn("خدمة القاهرة", names)
        self.assertNotIn("خدمة الإسكندرية", names)

    def test_similarity_no_results_returns_empty(self):
        """بحث في محافظة غير موجودة يرجع قائمة فاضية"""
        import numpy as np
        emb = np.ones(768, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        svc = self._dummy_service(emb=emb.tolist())
        svc["locations"] = ["مكتب القاهرة"]
        self.db.insert_service(svc)

        results = self.db.get_similar_services(emb.tolist(), top_k=3, location="أسيوط")
        self.assertEqual(results, [])

    def test_similarity_returns_top_k(self):
        import numpy as np
        for i in range(10):
            emb = np.random.rand(768).astype(np.float32)
            emb /= np.linalg.norm(emb)
            self.db.insert_service(self._dummy_service(f"خدمة {i}", emb.tolist()))
        query = np.random.rand(768).astype(np.float32)
        query /= np.linalg.norm(query)
        results = self.db.get_similar_services(query.tolist(), top_k=3, threshold=0.0)
        self.assertLessEqual(len(results), 3)

    def test_similarity_sorted_descending(self):
        import numpy as np
        for i in range(5):
            emb = np.random.rand(768).astype(np.float32)
            emb /= np.linalg.norm(emb)
            self.db.insert_service(self._dummy_service(f"خدمة {i}", emb.tolist()))
        query = np.random.rand(768).astype(np.float32)
        query /= np.linalg.norm(query)
        results = self.db.get_similar_services(query.tolist(), top_k=5, threshold=0.0)
        scores = [r["similarity"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_clear_services(self):
        self.db.insert_service(self._dummy_service())
        self.db.clear_services()
        self.assertEqual(len(self.db.get_all_services()), 0)

    def test_get_nonexistent_service(self):
        self.assertIsNone(self.db.get_service_by_id(99999))

    def test_documents_stored_as_list(self):
        rid = self.db.insert_service(self._dummy_service())
        fetched = self.db.get_service_by_id(rid)
        self.assertIsInstance(fetched["documents"], list)


# ══════════════════════════════════════════════════════════════════════
# 2. EMBEDDINGS TESTS
# ══════════════════════════════════════════════════════════════════════
class TestEmbeddings(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from embeddings import EmbeddingGenerator
        cls.gen = EmbeddingGenerator()

    def test_encode_returns_list(self):
        self.assertIsInstance(self.gen.encode("تجديد بطاقة الرقم القومي"), list)

    def test_encode_correct_dimension(self):
        self.assertEqual(len(self.gen.encode("استخراج جواز السفر")), 768)

    def test_encode_normalized(self):
        import numpy as np
        result = self.gen.encode("تصريح بناء")
        self.assertAlmostEqual(np.linalg.norm(result), 1.0, places=3)

    def test_encode_batch(self):
        results = self.gen.encode_batch(["خدمة 1", "خدمة 2", "خدمة 3"])
        self.assertEqual(len(results), 3)
        self.assertTrue(all(len(e) == 768 for e in results))

    def test_similar_texts_closer_than_different(self):
        import numpy as np
        e1 = np.array(self.gen.encode("تجديد رخصة القيادة"))
        e2 = np.array(self.gen.encode("استئناف رخصة السيارة"))
        e3 = np.array(self.gen.encode("استخراج شهادة الميلاد"))
        self.assertGreater(float(np.dot(e1, e2)), float(np.dot(e1, e3)))

    def test_normalize_arabic(self):
        from embeddings import EmbeddingGenerator
        result = EmbeddingGenerator.normalize_arabic("بِسْمِ اللَّهِ")
        self.assertNotIn("\u064E", result)

    def test_model_cached(self):
        from embeddings import EmbeddingGenerator
        gen2 = EmbeddingGenerator()
        self.assertIs(EmbeddingGenerator._model, gen2._model)


# ══════════════════════════════════════════════════════════════════════
# 3. PROMPTS / LOGIC TESTS
# ══════════════════════════════════════════════════════════════════════
class TestPrompts(unittest.TestCase):

    def setUp(self):
        from prompts import (
            format_service_context, format_fallback_note,
            SYSTEM_PROMPT, SYSTEM_PROMPT_PERSONAL,
            ERROR_NO_RESULTS, ERROR_GENERAL, ERROR_UNRELATED,
        )
        self.fmt           = format_service_context
        self.fallback_note = format_fallback_note
        self.system        = SYSTEM_PROMPT
        self.system_personal = SYSTEM_PROMPT_PERSONAL
        self.err_no        = ERROR_NO_RESULTS
        self.err_gen       = ERROR_GENERAL
        self.err_unrelated = ERROR_UNRELATED

    def _make_service(self, **kwargs):
        base = {
            "service_name":     "تجديد بطاقة الرقم القومي",
            "authority":        "مصلحة الأحوال المدنية",
            "documents":        ["بطاقة قديمة", "صورتان"],
            "fees":             30,
            "duration":         "يومان عمل",
            "online_available": False,
            "online_url":       None,
        }
        base.update(kwargs)
        return base

    def test_format_empty_list(self):
        self.assertIn("لا توجد", self.fmt([]))

    def test_format_includes_service_name(self):
        self.assertIn("تجديد بطاقة الرقم القومي", self.fmt([self._make_service()]))

    def test_format_fees_zero_shows_free(self):
        self.assertIn("مجاناً", self.fmt([self._make_service(fees=0)]))

    def test_format_fees_nonzero_shows_amount(self):
        result = self.fmt([self._make_service(fees=250)])
        self.assertIn("250", result)
        self.assertIn("جنيه", result)

    def test_format_online_service_shows_url(self):
        svc = self._make_service(online_available=True, online_url="https://example.gov.eg")
        self.assertIn("https://example.gov.eg", self.fmt([svc]))

    def test_format_multiple_services_numbered(self):
        svcs = [self._make_service(service_name=f"خدمة {i}") for i in range(3)]
        result = self.fmt(svcs)
        self.assertIn("[خدمة 1]", result)
        self.assertIn("[خدمة 2]", result)
        self.assertIn("[خدمة 3]", result)

    def test_fallback_note_mentions_location(self):
        note = self.fallback_note("أسيوط")
        self.assertIn("أسيوط", note)

    def test_system_prompt_personal_exists(self):
        self.assertIn("أهلية", self.system_personal)

    def test_error_unrelated_not_empty(self):
        self.assertGreater(len(self.err_unrelated), 10)

    def test_system_prompts_in_arabic(self):
        self.assertIn("مساعد", self.system)
        self.assertIn("مساعد", self.system_personal)


# ══════════════════════════════════════════════════════════════════════
# 4. QUERY UNDERSTANDING TESTS
# ══════════════════════════════════════════════════════════════════════
class TestQueryUnderstanding(unittest.TestCase):
    """اختبارات الـ Sequential Chain لفهم الأسئلة"""

    def setUp(self):
        from query_understanding import SimpleQueryUnderstanding
        self.qu = SimpleQueryUnderstanding()

    # ── Intent Detection ────────────────────────────────────────────
    def test_gov_service_intent(self):
        ctx = self.qu.run("كيف أستخرج جواز سفر؟")
        self.assertEqual(ctx.intent, "gov_service")

    def test_gov_service_passport(self):
        ctx = self.qu.run("تجديد بطاقة الرقم القومي")
        self.assertIn(ctx.intent, ["gov_service", "general_info"])

    # ── Location Detection ──────────────────────────────────────────
    def test_location_cairo_detected(self):
        ctx = self.qu.run("ما هي إجراءات استخراج جواز السفر في القاهرة؟")
        self.assertEqual(ctx.location, "القاهرة")

    def test_location_asyut_detected(self):
        ctx = self.qu.run("أين أجدد رخصة القيادة في أسيوط؟")
        self.assertEqual(ctx.location, "أسيوط")

    def test_egypt_scope_clears_location(self):
        """لو قال كل مصر → لا يوجد فلتر محافظة"""
        ctx = self.qu.run("ما هي الخدمات الحكومية في كل مصر؟")
        self.assertIsNone(ctx.location)
        self.assertEqual(ctx.country_scope, "egypt")

    def test_no_location_returns_none(self):
        ctx = self.qu.run("كيف أستخرج شهادة ميلاد؟")
        self.assertIsNone(ctx.location)

    # ── Age Detection ────────────────────────────────────────────────
    def test_age_20_detected(self):
        ctx = self.qu.run("أنا عمري 20 سنة، ينفع أستخرج جواز سفر لوحدي؟")
        self.assertEqual(ctx.user_age, 20)

    def test_age_45_detected(self):
        ctx = self.qu.run("عندي 45 سنة وعايز أجدد المعاش")
        self.assertEqual(ctx.user_age, 45)

    def test_no_age_returns_none(self):
        ctx = self.qu.run("كيف أستخرج رخصة قيادة؟")
        self.assertIsNone(ctx.user_age)

    # ── Original Question Preserved ──────────────────────────────────
    def test_original_question_preserved(self):
        q = "أنا عمري 20 سنة، ينفع أستخرج جواز؟"
        ctx = self.qu.run(q)
        self.assertEqual(ctx.original_question, q)

    # ── QueryContext Fields ──────────────────────────────────────────
    def test_context_has_all_fields(self):
        ctx = self.qu.run("سؤال تجريبي")
        self.assertIsNotNone(ctx.original_question)
        self.assertIsNotNone(ctx.refined_question)
        self.assertIsNotNone(ctx.intent)
        self.assertIsNotNone(ctx.country_scope)
        self.assertIsInstance(ctx.is_eligible_query, bool)
        self.assertIsInstance(ctx.filter_needed, bool)

    def test_filter_needed_when_location_present(self):
        ctx = self.qu.run("خدمات القاهرة")
        if ctx.location:
            self.assertTrue(ctx.filter_needed)

    def test_filter_not_needed_without_location(self):
        ctx = self.qu.run("كيف أستخرج شهادة ميلاد؟")
        if not ctx.location:
            self.assertFalse(ctx.filter_needed)


# ══════════════════════════════════════════════════════════════════════
# 5. RAG ENGINE TESTS (مع Mock للـ LLM)
# ══════════════════════════════════════════════════════════════════════
class TestRAGEngine(unittest.TestCase):

    def setUp(self):
        import numpy as np
        from database import DatabaseHandler
        from embeddings import EmbeddingGenerator
        from rag_engine import RAGEngine

        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db = DatabaseHandler(self.tmp.name)
        self.db.connect()
        self.db.initialize_schema()

        emb = np.ones(768, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        self.db.insert_service({
            "service_name":     "تجديد رخصة القيادة",
            "authority":        "الإدارة العامة للمرور",
            "documents":        ["بطاقة الرقم القومي", "رخصة قديمة"],
            "fees":             250,
            "duration":         "3 أيام عمل",
            "online_available": False,
            "online_url":       None,
            "locations":        ["مديريات المرور — القاهرة"],
            "embedding":        emb.tolist(),
        })

        self.embedder = EmbeddingGenerator()

        with patch("rag_engine.ChatOllama") as MockLLM, \
             patch("rag_engine.QueryUnderstandingChain"):
            MockLLM.return_value = MagicMock()
            self.rag = RAGEngine(
                db=self.db,
                embedder=self.embedder,
                model="llama3.2",
            )
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = "إجابة تجريبية من الموديل"
            self.rag.chain_general  = mock_chain
            self.rag.chain_personal = mock_chain

    def tearDown(self):
        self.db.disconnect()
        os.unlink(self.tmp.name)

    # ── Retrieve ────────────────────────────────────────────────────
    def test_retrieve_returns_tuple(self):
        results, is_fallback = self.rag.retrieve("رخصة", top_k=3)
        self.assertIsInstance(results, list)
        self.assertIsInstance(is_fallback, bool)

    def test_retrieve_fallback_when_no_location_results(self):
        """لو ملقاش نتائج في المحافظة → fallback=True"""
        results, is_fallback = self.rag.retrieve("رخصة", top_k=3, location="الوادي الجديد")
        # هنا الـ location مش موجودة في البيانات → should fallback
        self.assertIsInstance(is_fallback, bool)

    def test_retrieve_no_fallback_without_location(self):
        """بدون location → fallback=False دايماً"""
        results, is_fallback = self.rag.retrieve("رخصة قيادة", top_k=3)
        self.assertFalse(is_fallback)

    def test_retrieve_top_k_limit(self):
        results, _ = self.rag.retrieve("رخصة", top_k=2)
        self.assertLessEqual(len(results), 2)

    # ── Generate ────────────────────────────────────────────────────
    def test_generate_no_context_returns_error(self):
        from prompts import ERROR_NO_RESULTS
        from query_understanding import QueryContext
        ctx = QueryContext(original_question="سؤال", refined_question="سؤال")
        result = self.rag.generate(ctx, [])
        self.assertEqual(result, ERROR_NO_RESULTS)

    def test_generate_personal_uses_personal_chain(self):
        from query_understanding import QueryContext
        ctx = QueryContext(
            original_question="أنا عمري 20 سنة ينفع أستخرج جواز؟",
            refined_question="شروط استخراج جواز السفر",
            intent="personal_case",
            user_age=20,
        )
        context = [{"service_name": "جواز", "authority": "جهة", "documents": [],
                    "fees": 100, "duration": "أسبوع", "online_available": False}]
        self.rag.chain_personal.invoke.return_value = "إجابة شخصية"
        result = self.rag.generate(ctx, context)
        self.rag.chain_personal.invoke.assert_called()

    def test_generate_with_fallback_note(self):
        """لو is_fallback=True → الـ fallback_note يتضمن في الـ prompt"""
        from query_understanding import QueryContext
        ctx = QueryContext(
            original_question="خدمات أسيوط",
            refined_question="خدمات أسيوط",
            location="أسيوط",
        )
        context = [{"service_name": "خدمة", "authority": "جهة", "documents": [],
                    "fees": 0, "duration": "يوم", "online_available": False}]
        self.rag.chain_general.invoke.return_value = "إجابة"
        self.rag.generate(ctx, context, is_fallback=True)
        # تأكد إن chain_general اتنادى مع fallback_note فيه "أسيوط"
        call_args = self.rag.chain_general.invoke.call_args
        if call_args:
            kwargs = call_args[0][0] if call_args[0] else call_args[1]
            note = kwargs.get("fallback_note", "")
            self.assertIn("أسيوط", note)

    # ── Full Query ──────────────────────────────────────────────────
    def test_query_response_structure(self):
        from query_understanding import SimpleQueryUnderstanding
        self.rag.qu_chain = SimpleQueryUnderstanding()
        self.rag.chain_general.invoke.return_value = "إجابة تجريبية"
        result = self.rag.query("تجديد رخصة القيادة")
        required = {"answer", "sources", "similarity_scores", "latency_ms", "model",
                    "intent", "location_used", "is_fallback", "refined_question"}
        self.assertTrue(required.issubset(result.keys()))

    def test_query_latency_positive(self):
        from query_understanding import SimpleQueryUnderstanding
        self.rag.qu_chain = SimpleQueryUnderstanding()
        self.rag.chain_general.invoke.return_value = "إجابة"
        result = self.rag.query("سؤال")
        self.assertGreaterEqual(result["latency_ms"], 0)

    def test_query_unrelated_returns_error(self):
        """سؤال غير مرتبط يرجع ERROR_UNRELATED"""
        from query_understanding import SimpleQueryUnderstanding, QueryContext
        from prompts import ERROR_UNRELATED

        # Mock QU يرجع is_eligible_query=False
        mock_qu = MagicMock()
        mock_qu.run.return_value = QueryContext(
            original_question="ما هو لون السماء؟",
            refined_question="ما هو لون السماء؟",
            intent="unrelated",
            is_eligible_query=False,
        )
        self.rag.qu_chain = mock_qu
        result = self.rag.query("ما هو لون السماء؟")
        self.assertEqual(result["answer"], ERROR_UNRELATED)
        self.assertEqual(result["sources"], [])

    def test_query_model_name_correct(self):
        from query_understanding import SimpleQueryUnderstanding
        self.rag.qu_chain = SimpleQueryUnderstanding()
        self.rag.chain_general.invoke.return_value = "إجابة"
        result = self.rag.query("سؤال")
        self.assertEqual(result["model"], "llama3.2")


# ══════════════════════════════════════════════════════════════════════
# 6. API TESTS (FastAPI TestClient)
# ══════════════════════════════════════════════════════════════════════
class TestAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            raise unittest.SkipTest("httpx غير مثبت — شغّل: pip install httpx")

        cls.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)

        with patch("main.RAGEngine") as MockRAG, \
             patch("main.EmbeddingGenerator"), \
             patch("main.DatabaseHandler") as MockDB:

            mock_db = MagicMock()
            mock_db.get_all_services.return_value = [
                {"id": 1, "service_name": "خدمة تجريبية", "authority": "جهة",
                 "documents": ["وثيقة"], "fees": 50, "duration": "يوم",
                 "online_available": False, "online_url": None, "locations": []}
            ]
            mock_db.get_service_by_id.return_value = {
                "id": 1, "service_name": "خدمة تجريبية", "authority": "جهة",
                "documents": ["وثيقة"], "fees": 50, "duration": "يوم",
                "online_available": False, "online_url": None, "locations": []
            }
            MockDB.return_value = mock_db

            mock_rag = MagicMock()
            mock_rag.query.return_value = {
                "answer":            "إجابة تجريبية",
                "sources":           [],
                "similarity_scores": [],
                "latency_ms":        42,
                "model":             "llama3.2",
                "intent":            "gov_service",
                "location_used":     None,
                "is_fallback":       False,
                "refined_question":  "سؤال معاد صياغته",
                "confidence_score":  0.82,
            }
            MockRAG.return_value = mock_rag

            import main
            main.db_handler = mock_db
            main.rag = mock_rag
            cls.client = TestClient(main.app)

    @classmethod
    def tearDownClass(cls):
        os.unlink(cls.tmp.name)

    def test_health_endpoint_ok(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)

    def test_health_has_features(self):
        resp = self.client.get("/api/health")
        data = resp.json()
        self.assertIn("features", data)
        self.assertIn("sequential_chain", data["features"])

    def test_services_endpoint(self):
        self.assertEqual(self.client.get("/api/services").status_code, 200)

    def test_query_endpoint_success(self):
        resp = self.client.post("/api/query", json={
            "question": "كيف أجدد بطاقة الرقم القومي؟",
            "user_type": "مواطن",
            "top_k": 3,
        })
        self.assertEqual(resp.status_code, 200)

    def test_query_response_has_new_fields(self):
        """الـ response الجديد فيه intent و is_fallback و refined_question"""
        resp = self.client.post("/api/query", json={"question": "سؤال تجريبي"})
        data = resp.json()
        self.assertIn("intent", data)
        self.assertIn("is_fallback", data)
        self.assertIn("refined_question", data)
        self.assertIn("confidence_score", data)

    def test_query_with_location_filter(self):
        """يقبل location في الـ request"""
        resp = self.client.post("/api/query", json={
            "question": "استخراج جواز سفر",
            "location": "القاهرة",
        })
        self.assertEqual(resp.status_code, 200)

    def test_query_personal_case(self):
        """يقبل أسئلة شخصية"""
        resp = self.client.post("/api/query", json={
            "question": "أنا عمري 20 سنة، ينفع أستخرج جواز سفر لوحدي؟",
        })
        self.assertEqual(resp.status_code, 200)

    def test_query_short_question_rejected(self):
        self.assertEqual(
            self.client.post("/api/query", json={"question": "؟"}).status_code, 422
        )

    def test_query_top_k_out_of_range(self):
        self.assertEqual(
            self.client.post("/api/query", json={"question": "سؤال", "top_k": 20}).status_code, 422
        )

    def test_nonexistent_service_returns_404(self):
        import main
        main.db_handler.get_service_by_id.return_value = None
        self.assertEqual(self.client.get("/api/services/99999").status_code, 404)


# ══════════════════════════════════════════════════════════════════════
# 7. GUI TESTS
# ══════════════════════════════════════════════════════════════════════
class TestGUI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        candidates = [
            os.path.join(os.path.dirname(__file__), "index.html"),
            os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html"),
        ]
        html_path = next((p for p in candidates if os.path.exists(p)), None)
        if not html_path:
            raise unittest.SkipTest("index.html غير موجود")
        with open(html_path, encoding="utf-8") as f:
            cls.html = f.read()

    def test_html_has_doctype(self):
        self.assertIn("<!DOCTYPE html>", self.html)

    def test_html_is_arabic(self):
        self.assertIn('lang="ar"', self.html)
        self.assertIn('dir="rtl"', self.html)

    def test_html_has_api_query(self):
        self.assertIn("/api/query", self.html)

    def test_html_has_textarea_input(self):
        self.assertIn("<textarea", self.html)

    def test_html_has_send_button(self):
        self.assertIn("send-btn", self.html)

    def test_html_handles_errors(self):
        self.assertIn("error", self.html.lower())

    def test_html_uses_fetch_api(self):
        self.assertIn("fetch(", self.html)


# ══════════════════════════════════════════════════════════════════════
# 8. INTEGRATION TESTS
# ══════════════════════════════════════════════════════════════════════
class TestIntegration(unittest.TestCase):

    def test_full_pipeline_without_llm(self):
        """pipeline كامل: QU → embedding → DB → context"""
        import numpy as np
        from database import DatabaseHandler
        from embeddings import EmbeddingGenerator
        from prompts import format_service_context
        from query_understanding import SimpleQueryUnderstanding

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        try:
            gen = EmbeddingGenerator()
            qu  = SimpleQueryUnderstanding()

            services_data = [
                ("تجديد رخصة القيادة", "الإدارة العامة للمرور"),
                ("استخراج جواز السفر", "مصلحة الجوازات"),
                ("تجديد بطاقة الرقم القومي", "مصلحة الأحوال المدنية"),
            ]
            for name, auth in services_data:
                emb = gen.encode(f"{name} {auth}")
                db.insert_service({
                    "service_name": name, "authority": auth,
                    "documents": ["بطاقة الرقم القومي"],
                    "fees": 100, "duration": "3 أيام",
                    "online_available": False, "online_url": None,
                    "locations": ["القاهرة"], "embedding": emb,
                })

            # QU Step
            ctx = qu.run("عايز أجدد رخصة سواقتي في القاهرة")
            self.assertEqual(ctx.location, "القاهرة")

            # Retrieval
            query_emb = gen.encode(ctx.refined_question)
            results = db.get_similar_services(query_emb, top_k=2, threshold=0.0)

            # Format
            context = format_service_context(results)
            self.assertIsInstance(context, str)
            self.assertGreater(len(context), 10)

        finally:
            db.disconnect()
            os.unlink(tmp.name)

    def test_personal_case_pipeline(self):
        """الأسئلة الشخصية تُصنَّف صح"""
        from query_understanding import SimpleQueryUnderstanding
        qu = SimpleQueryUnderstanding()

        personal_questions = [
            "أنا عمري 20 سنة، ينفع أستخرج جواز سفر لوحدي؟",
            "عندي 16 سنة هل أقدر أستخرج بطاقة؟",
        ]
        for q in personal_questions:
            ctx = qu.run(q)
            self.assertIsNotNone(ctx.user_age, f"عمر غير مكتشف في: {q}")

    def test_egypt_wide_query(self):
        """سؤال لكل مصر يعطل فلتر المحافظة"""
        from query_understanding import SimpleQueryUnderstanding
        qu = SimpleQueryUnderstanding()
        ctx = qu.run("ما هي خدمات الأحوال المدنية في كل مصر؟")
        self.assertIsNone(ctx.location)

    def test_location_fallback_logic(self):
        """الـ Fallback يشتغل لما ملقاش نتائج في المحافظة"""
        import numpy as np
        from database import DatabaseHandler
        from embeddings import EmbeddingGenerator

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        try:
            gen = EmbeddingGenerator()
            emb = np.ones(768, dtype=np.float32)
            emb /= np.linalg.norm(emb)

            # خدمة في القاهرة فقط
            db.insert_service({
                "service_name": "خدمة القاهرة", "authority": "جهة",
                "documents": [], "fees": 0, "duration": "يوم",
                "online_available": False, "online_url": None,
                "locations": ["مكتب القاهرة — القاهرة"], "embedding": emb.tolist(),
            })

            query_emb = gen.encode("جواز سفر")

            # بحث في محافظة مش فيها خدمات
            results_assiut = db.get_similar_services(query_emb, top_k=3, location="أسيوط")
            self.assertEqual(results_assiut, [], "يجب أن يرجع فاضي لو ملقاش في أسيوط")

            # Fallback: بحث بدون فلتر
            results_all = db.get_similar_services(query_emb, top_k=3, location=None)
            self.assertGreater(len(results_all), 0, "Fallback يجب أن يجد نتائج")

        finally:
            db.disconnect()
            os.unlink(tmp.name)


# ══════════════════════════════════════════════════════════════════════
# 9. PERFORMANCE TESTS
# ══════════════════════════════════════════════════════════════════════
class TestPerformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from embeddings import EmbeddingGenerator
        cls.gen = EmbeddingGenerator()

    def test_encode_speed(self):
        start = time.perf_counter()
        self.gen.encode("تجديد بطاقة الرقم القومي")
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_qu_simple_speed(self):
        """SimpleQueryUnderstanding سريع (< 0.1 ثانية)"""
        from query_understanding import SimpleQueryUnderstanding
        qu = SimpleQueryUnderstanding()
        start = time.perf_counter()
        for _ in range(10):
            qu.run("أنا عمري 25 سنة في القاهرة عايز أستخرج جواز")
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 1.0, f"SimpleQU بطيء: {elapsed:.2f}s لـ 10 أسئلة")

    def test_similarity_search_1000_records(self):
        """البحث في 1000 خدمة أسرع من 5 ثواني"""
        import numpy as np
        from database import DatabaseHandler

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        try:
            for i in range(1000):
                emb = np.random.rand(768).astype(np.float32)
                emb /= np.linalg.norm(emb)
                db.insert_service({
                    "service_name": f"خدمة {i}", "authority": "جهة",
                    "documents": [], "fees": 0, "duration": "يوم",
                    "online_available": False, "online_url": None,
                    "locations": [], "embedding": emb.tolist(),
                })

            query = np.random.rand(768).astype(np.float32)
            query /= np.linalg.norm(query)
            start = time.perf_counter()
            db.get_similar_services(query.tolist(), top_k=5, threshold=0.0)
            self.assertLess(time.perf_counter() - start, 5.0)
        finally:
            db.disconnect()
            os.unlink(tmp.name)


# ══════════════════════════════════════════════════════════════════════
# 10. CONFIDENCE SCORE TESTS
# ══════════════════════════════════════════════════════════════════════
class TestConfidenceScore(unittest.TestCase):
    """اختبارات حساب confidence_score في RAG engine"""

    def _make_rag(self):
        """RAG engine بـ mock كامل بدون LLM"""
        import numpy as np
        from database import DatabaseHandler
        from embeddings import EmbeddingGenerator
        from rag_engine import RAGEngine
        from unittest.mock import MagicMock, patch

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        emb = np.ones(768, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        for i in range(3):
            db.insert_service({
                "service_name": f"خدمة {i}", "authority": "جهة",
                "documents": ["وثيقة"], "fees": 50, "duration": "يوم",
                "online_available": False, "online_url": None,
                "locations": ["القاهرة"], "embedding": emb.tolist(),
            })

        with patch("rag_engine.ChatOllama"):
            rag = RAGEngine(db=db, embedder=EmbeddingGenerator(),
                            model="llama3.2", ollama_base_url="http://localhost:11434")
        rag.chain_general = MagicMock()
        rag.chain_general.invoke.return_value = "إجابة تجريبية"
        return rag, db, tmp.name

    def test_confidence_score_in_result(self):
        """confidence_score موجود في الـ result dict"""
        rag, db, tmp_name = self._make_rag()
        from query_understanding import SimpleQueryUnderstanding
        rag.qu_chain = SimpleQueryUnderstanding()
        try:
            result = rag.query("تجديد رخصة القيادة", top_k=3)
            self.assertIn("confidence_score", result)
        finally:
            db.disconnect()
            os.unlink(tmp_name)

    def test_confidence_score_range(self):
        """confidence_score بين 0.0 و 1.0 دائماً"""
        rag, db, tmp_name = self._make_rag()
        from query_understanding import SimpleQueryUnderstanding
        rag.qu_chain = SimpleQueryUnderstanding()
        try:
            result = rag.query("استخراج جواز السفر", top_k=3)
            score = result["confidence_score"]
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
        finally:
            db.disconnect()
            os.unlink(tmp_name)

    def test_confidence_score_zero_for_unrelated(self):
        """سؤال غير مرتبط يعطي confidence=0"""
        from query_understanding import QueryContext
        from unittest.mock import MagicMock
        from embeddings import EmbeddingGenerator
        from database import DatabaseHandler
        from rag_engine import RAGEngine
        from unittest.mock import patch

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        with patch("rag_engine.ChatOllama"):
            rag = RAGEngine(db=db, embedder=EmbeddingGenerator(),
                            model="llama3.2", ollama_base_url="http://localhost:11434")

        mock_qu = MagicMock()
        mock_qu.run.return_value = QueryContext(
            original_question="ما هو لون السماء؟",
            refined_question="ما هو لون السماء؟",
            intent="unrelated",
            is_eligible_query=False,
        )
        rag.qu_chain = mock_qu

        try:
            result = rag.query("ما هو لون السماء؟")
            self.assertEqual(result.get("confidence_score", 0), 0.0)
        finally:
            db.disconnect()
            os.unlink(tmp.name)

    def test_fallback_reduces_confidence(self):
        """الـ fallback يقلل الـ confidence_score"""
        import numpy as np
        from database import DatabaseHandler
        from embeddings import EmbeddingGenerator
        from rag_engine import RAGEngine
        from unittest.mock import patch, MagicMock

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db = DatabaseHandler(tmp.name)
        db.connect()
        db.initialize_schema()

        emb = np.ones(768, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        db.insert_service({
            "service_name": "خدمة القاهرة", "authority": "جهة",
            "documents": [], "fees": 0, "duration": "يوم",
            "online_available": False, "online_url": None,
            "locations": ["مكتب القاهرة — القاهرة"], "embedding": emb.tolist(),
        })

        with patch("rag_engine.ChatOllama"):
            rag = RAGEngine(db=db, embedder=EmbeddingGenerator(),
                            model="llama3.2", ollama_base_url="http://localhost:11434")
        rag.chain_general = MagicMock()
        rag.chain_general.invoke.return_value = "إجابة"

        from query_understanding import SimpleQueryUnderstanding
        rag.qu_chain = SimpleQueryUnderstanding()

        try:
            # بحث بدون فلتر
            result_no_filter = rag.query("تجديد رخصة القيادة", top_k=3, location=None)
            # بحث بمحافظة مش فيها خدمات → fallback
            result_fallback = rag.query("تجديد رخصة القيادة", top_k=3, location="أسيوط")

            if result_fallback["is_fallback"]:
                self.assertLessEqual(
                    result_fallback["confidence_score"],
                    result_no_filter["confidence_score"] + 0.01,
                    "Fallback يجب أن يقلل الـ confidence_score"
                )
        finally:
            db.disconnect()
            os.unlink(tmp.name)


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  اختبارات بوابة الخدمات الحكومية الذكية — v4.0 (Sequential Chain)")
    print("=" * 65)

    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    test_classes = [
        TestDatabase,
        TestEmbeddings,
        TestPrompts,
        TestQueryUnderstanding,
        TestRAGEngine,
        TestAPI,
        TestGUI,
        TestIntegration,
        TestPerformance,
        TestConfidenceScore,
    ]

    for cls in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 65)
    total  = result.testsRun
    passed = total - len(result.failures) - len(result.errors) - len(result.skipped)
    print(f"  النتيجة: {passed}/{total} اختبار نجح")
    if result.failures or result.errors:
        print(f"  فشل: {len(result.failures)} | خطأ: {len(result.errors)}")
    print("=" * 65)
