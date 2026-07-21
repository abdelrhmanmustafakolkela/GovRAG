# === FILE: backend/data_layer.py ===
"""
Data Layer  (S3 + SQL)
======================
طبقة بيانات موحّدة تجمع:

  ┌─────────────────────────────────────────────┐
  │  SQL  (SQLite / PostgreSQL)                  │
  │  ← structured metadata: services table      │
  │  ← query logs, user sessions                │
  └─────────────────────────────────────────────┘
  ┌─────────────────────────────────────────────┐
  │  S3  (AWS S3 / MinIO / Local Mock)           │
  │  ← documents: PDFs, images, raw files       │
  │  ← chunk snapshots (JSON)                   │
  │  ← audit logs (JSONL)                       │
  └─────────────────────────────────────────────┘

في بيئة dev: S3 يُحاكَى بـ local filesystem تحت data/s3_mock/
في بيئة prod: اضبط S3_BUCKET + AWS_* في .env
"""

import os
import json
import time
import sqlite3
import logging
import hashlib
from pathlib import Path
from typing import Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────
S3_MOCK_ROOT = os.getenv("S3_MOCK_ROOT",  "data/s3_mock")
S3_BUCKET    = os.getenv("S3_BUCKET",      "")      # فارغ = local mock
DB_PATH      = os.getenv("DB_PATH",        "gov_rag.db")


# ══════════════════════════════════════════════════════════════════════
#  SQL Layer
# ══════════════════════════════════════════════════════════════════════

class SQLLayer:
    """
    يدير:
      - جدول services (نفس الـ schema القديم + حقول جديدة)
      - جدول query_logs (يسجّل كل query)
      - جدول chunk_index (metadata الـ chunks)
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None

    def connect(self) -> None:
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        logger.info(f"SQLLayer connected: {self.db_path}")

    def disconnect(self) -> None:
        if self.conn:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS services (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                service_name      TEXT    NOT NULL,
                authority         TEXT    NOT NULL,
                documents         TEXT    NOT NULL DEFAULT '[]',  -- JSON
                fees              INTEGER,
                duration          TEXT,
                online_available  INTEGER DEFAULT 0,
                online_url        TEXT,
                locations         TEXT    DEFAULT '[]',           -- JSON
                embedding         TEXT    NOT NULL DEFAULT '[]',  -- JSON (backward compat)
                s3_key            TEXT,
                chunk_count       INTEGER DEFAULT 0,
                created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                question        TEXT    NOT NULL,
                refined_q       TEXT,
                intent          TEXT,
                location        TEXT,
                strategy        TEXT,
                latency_ms      INTEGER,
                confidence      REAL,
                sources_count   INTEGER,
                is_fallback     INTEGER DEFAULT 0,
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunk_index (
                chunk_id    TEXT    PRIMARY KEY,
                service_id  INTEGER NOT NULL,
                chunk_type  TEXT,
                text_hash   TEXT,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (service_id) REFERENCES services(id)
            );
        """)
        self.conn.commit()

    # ── Services CRUD ─────────────────────────────────────────────────

    def insert_service(self, svc: dict[str, Any]) -> int:
        cur = self.conn.execute("""
            INSERT INTO services
                (service_name, authority, documents, fees, duration,
                 online_available, online_url, locations, s3_key)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (
            svc["service_name"],
            svc["authority"],
            json.dumps(svc.get("documents", []), ensure_ascii=False),
            svc.get("fees"),
            svc.get("duration"),
            1 if svc.get("online_available") else 0,
            svc.get("online_url"),
            json.dumps(svc.get("locations", []), ensure_ascii=False),
            svc.get("s3_key"),
        ))
        self.conn.commit()
        return cur.lastrowid

    def get_services(self, ids: list[int] | None = None) -> list[dict[str, Any]]:
        if ids:
            placeholders = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"SELECT * FROM services WHERE id IN ({placeholders}) ORDER BY id",
                ids,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM services ORDER BY id").fetchall()
        return [self._parse_row(r) for r in rows]

    def update_chunk_count(self, service_id: int, count: int) -> None:
        self.conn.execute(
            "UPDATE services SET chunk_count=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (count, service_id),
        )
        self.conn.commit()

    def clear_services(self) -> None:
        self.conn.execute("DELETE FROM services")
        self.conn.commit()

    # ── Query Logging ─────────────────────────────────────────────────

    def log_query(self, log: dict[str, Any]) -> None:
        try:
            self.conn.execute("""
                INSERT INTO query_logs
                    (question, refined_q, intent, location, strategy,
                     latency_ms, confidence, sources_count, is_fallback)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (
                log.get("question", ""),
                log.get("refined_q"),
                log.get("intent"),
                log.get("location"),
                log.get("strategy"),
                log.get("latency_ms"),
                log.get("confidence"),
                log.get("sources_count", 0),
                1 if log.get("is_fallback") else 0,
            ))
            self.conn.commit()
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")

    # ── Chunk Index ───────────────────────────────────────────────────

    def register_chunks(self, service_id: int, chunk_ids: list[str], chunk_types: list[str], texts: list[str]) -> None:
        rows = []
        for cid, ctype, text in zip(chunk_ids, chunk_types, texts):
            text_hash = hashlib.md5(text.encode()).hexdigest()
            rows.append((cid, service_id, ctype, text_hash))
        self.conn.executemany(
            "INSERT OR REPLACE INTO chunk_index (chunk_id, service_id, chunk_type, text_hash) VALUES (?,?,?,?)",
            rows,
        )
        self.conn.commit()

    @staticmethod
    def _parse_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for f in ("documents", "locations"):
            if isinstance(item.get(f), str):
                try:
                    item[f] = json.loads(item[f])
                except Exception:
                    pass
        item["online_available"] = bool(item.get("online_available", 0))
        return item


# ══════════════════════════════════════════════════════════════════════
#  S3 Layer  (Local Mock أو AWS)
# ══════════════════════════════════════════════════════════════════════

class S3Layer:
    """
    Unified S3 interface:
      - في dev: يكتب / يقرأ من local filesystem (data/s3_mock/)
      - في prod: يستخدم boto3 مع AWS S3

    Keys convention:
      services/{id}/document.pdf   ← الوثيقة الأصلية
      chunks/{id}.json             ← snapshot للـ chunks
      logs/queries/{date}.jsonl    ← audit logs
    """

    def __init__(self, bucket: str = S3_BUCKET, mock_root: str = S3_MOCK_ROOT):
        self.bucket   = bucket
        self.mock_root = Path(mock_root)
        self.use_real_s3 = bool(bucket and os.getenv("AWS_ACCESS_KEY_ID"))

        if self.use_real_s3:
            import boto3
            self._s3 = boto3.client("s3")
            logger.info(f"S3Layer → real AWS S3 bucket='{bucket}'")
        else:
            self.mock_root.mkdir(parents=True, exist_ok=True)
            logger.info(f"S3Layer → local mock at '{self.mock_root}'")

    def put(self, key: str, data: bytes | str, content_type: str = "application/octet-stream") -> str:
        """رفع object — يرجع الـ key."""
        if isinstance(data, str):
            data = data.encode("utf-8")

        if self.use_real_s3:
            self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        else:
            path = self.mock_root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        logger.debug(f"S3.put: {key} ({len(data)} bytes)")
        return key

    def get(self, key: str) -> bytes | None:
        """تحميل object."""
        try:
            if self.use_real_s3:
                resp = self._s3.get_object(Bucket=self.bucket, Key=key)
                return resp["Body"].read()
            else:
                path = self.mock_root / key
                return path.read_bytes() if path.exists() else None
        except Exception as e:
            logger.warning(f"S3.get failed [{key}]: {e}")
            return None

    def save_chunks_snapshot(self, service_id: int, chunks_data: list[dict]) -> str:
        """يحفظ snapshot JSON للـ chunks."""
        key = f"chunks/{service_id}.json"
        self.put(key, json.dumps(chunks_data, ensure_ascii=False, indent=2), "application/json")
        return key

    def append_query_log(self, log_entry: dict[str, Any]) -> None:
        """يُلحق سطر audit log لملف JSONL يومي."""
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        key = f"logs/queries/{date_str}.jsonl"
        existing = self.get(key) or b""
        line = json.dumps(log_entry, ensure_ascii=False) + "\n"
        self.put(key, existing + line.encode(), "application/x-ndjson")

    def put_document(self, service_id: int, filename: str, data: bytes) -> str:
        """يرفع وثيقة خدمة (PDF مثلاً)."""
        key = f"services/{service_id}/{filename}"
        return self.put(key, data, "application/pdf")


# ══════════════════════════════════════════════════════════════════════
#  Unified DataLayer (facade)
# ══════════════════════════════════════════════════════════════════════

class DataLayer:
    """
    Facade يجمع SQL + S3 في interface واحد.
    هو الـ source of truth للـ RAG pipeline.
    """

    def __init__(self, db_path: str = DB_PATH, s3_bucket: str = S3_BUCKET):
        self.sql = SQLLayer(db_path)
        self.s3  = S3Layer(s3_bucket)

    def connect(self) -> None:
        self.sql.connect()

    def disconnect(self) -> None:
        self.sql.disconnect()

    def get_all_services(self) -> list[dict[str, Any]]:
        return self.sql.get_services()

    def get_services_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        return self.sql.get_services(ids=ids)

    def insert_service(self, svc: dict[str, Any]) -> int:
        return self.sql.insert_service(svc)

    def clear_services(self) -> None:
        self.sql.clear_services()

    def log_query(self, **kwargs) -> None:
        self.sql.log_query(kwargs)
        try:
            self.s3.append_query_log({**kwargs, "ts": time.time()})
        except Exception:
            pass
