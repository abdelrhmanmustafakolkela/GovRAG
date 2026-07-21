"""
conftest.py — إعدادات pytest المشتركة لكل الـ tests.

يتضمن:
  - fixtures مشتركة (db مؤقت، embedding generator)
  - markers مخصصة (slow, integration, unit)
  - تجاهل تحذيرات مكتبات خارجية
"""

import os
import sys
import tempfile
import warnings
import pytest

# أضف مسار backend لـ sys.path حتى لو شغّلنا pytest من المجلد الجذر
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── تجاهل تحذيرات المكتبات الخارجية ──────────────────────────────────
def pytest_configure(config):
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")
    warnings.filterwarnings("ignore", category=UserWarning,        module="torch")
    warnings.filterwarnings("ignore", category=FutureWarning,      module="transformers")

    # تسجيل الـ markers المخصصة
    config.addinivalue_line("markers", "slow: اختبارات بطيئة (embeddings, DB كبير)")
    config.addinivalue_line("markers", "integration: اختبارات تكامل (pipeline كامل)")
    config.addinivalue_line("markers", "unit: اختبارات وحدة (بدون I/O)")
    config.addinivalue_line("markers", "llm: يحتاج Ollama شغال")


# ── Fixture: قاعدة بيانات مؤقتة ──────────────────────────────────────
@pytest.fixture(scope="function")
def tmp_db():
    """يُنشئ DatabaseHandler على ملف مؤقت ويمسحه بعد الاختبار."""
    from database import DatabaseHandler
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    db = DatabaseHandler(tmp.name)
    db.connect()
    db.initialize_schema()
    yield db
    db.disconnect()
    os.unlink(tmp.name)


# ── Fixture: embedding generator (shared للسرعة) ─────────────────────
@pytest.fixture(scope="session")
def embedder():
    """يُحمّل الـ embedding model مرة واحدة لكل session."""
    from embeddings import EmbeddingGenerator
    return EmbeddingGenerator()


# ── Fixture: خدمة وهمية جاهزة للإدراج ───────────────────────────────
@pytest.fixture
def dummy_service(embedder):
    """يُعيد dict خدمة حكومية جاهز مع embedding حقيقي."""
    emb = embedder.encode("خدمة حكومية اختبار")
    return {
        "service_name":     "خدمة اختبار",
        "authority":        "جهة اختبار",
        "documents":        ["وثيقة 1", "وثيقة 2"],
        "fees":             100,
        "duration":         "يوم عمل",
        "online_available": True,
        "online_url":       "https://example.gov.eg",
        "locations":        ["مكتب القاهرة — القاهرة"],
        "embedding":        emb,
    }


# ── Fixture: SimpleQueryUnderstanding ────────────────────────────────
@pytest.fixture(scope="session")
def simple_qu():
    from query_understanding import SimpleQueryUnderstanding
    return SimpleQueryUnderstanding()
