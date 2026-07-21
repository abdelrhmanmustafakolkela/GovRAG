# === FILE: backend/database.py ===
"""
Compatibility shim للـ v7.
كل الملفات اللي بتعمل:
    from database import DatabaseHandler
هتشتغل عادي — DatabaseHandler دلوقتي هو SQLLayer من data_layer.py
مع نفس الـ interface القديم بالكامل (connect, initialize_schema, insert_service, ...).
"""

from data_layer import SQLLayer as _SQLLayer
import json
import logging
import numpy as np
from typing import Any, Optional

logger = logging.getLogger(__name__)


class DatabaseHandler:
    """
    نفس الـ API القديم بالضبط — يشتغل فوق SQLLayer.
    يدعم: connect / disconnect / initialize_schema /
           insert_service / get_similar_services /
           get_service_by_id / get_all_services / clear_services
    """

    def __init__(self, db_path: str = "gov_rag.db"):
        self._sql = _SQLLayer(db_path)
        # expose conn directly للكود اللي يحتاجه
        self.conn = None
        self.db_path = db_path

    # ── Lifecycle ─────────────────────────────────────────────────────

    def connect(self) -> None:
        self._sql.connect()
        self.conn = self._sql.conn

    def disconnect(self) -> None:
        self._sql.disconnect()

    def initialize_schema(self) -> None:
        """يضيف عمود embedding لو مش موجود (backward compat)."""
        self._sql._init_schema()
        # أضف عمود embedding لو schema القديم
        try:
            self._sql.conn.execute(
                "ALTER TABLE services ADD COLUMN embedding TEXT NOT NULL DEFAULT '[]'"
            )
            self._sql.conn.commit()
        except Exception:
            pass  # العمود موجود بالفعل

    # ── CRUD ──────────────────────────────────────────────────────────

    def insert_service(self, service_data: dict[str, Any]) -> int:
        """نفس الـ signature القديم — يقبل embedding في الـ dict."""
        import sqlite3
        cur = self._sql.conn.execute("""
            INSERT INTO services
                (service_name, authority, documents, fees, duration,
                 online_available, online_url, locations, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            service_data["service_name"],
            service_data["authority"],
            json.dumps(service_data.get("documents", []), ensure_ascii=False),
            service_data.get("fees"),
            service_data.get("duration"),
            1 if service_data.get("online_available") else 0,
            service_data.get("online_url"),
            json.dumps(service_data.get("locations", []), ensure_ascii=False),
            json.dumps(service_data.get("embedding", []), ensure_ascii=False),
        ))
        self._sql.conn.commit()
        return cur.lastrowid

    def get_similar_services(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        threshold: float = 0.65,
        location: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Cosine similarity في Python — نفس الـ v6 بالضبط."""
        rows = self._sql.conn.execute("""
            SELECT id, service_name, authority, documents, fees, duration,
                   online_available, online_url, locations, embedding
            FROM services
        """).fetchall()

        q = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []

        scored = []
        for row in rows:
            if location:
                try:
                    locs = json.loads(row["locations"]) if isinstance(row["locations"], str) else row["locations"]
                except Exception:
                    locs = []
                if not any(location in loc for loc in locs):
                    continue

            emb_raw = row["embedding"]
            if not emb_raw or emb_raw == "[]":
                continue
            emb = np.array(json.loads(emb_raw) if isinstance(emb_raw, str) else emb_raw, dtype=np.float32)
            emb_norm = np.linalg.norm(emb)
            if emb_norm == 0:
                continue
            sim = float(np.dot(q, emb) / (q_norm * emb_norm))
            if sim >= threshold:
                item = self._row_to_dict(row)
                item["similarity"] = round(sim, 4)
                scored.append((sim, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_service_by_id(self, service_id: int) -> Optional[dict[str, Any]]:
        row = self._sql.conn.execute("""
            SELECT id, service_name, authority, documents, fees, duration,
                   online_available, online_url, locations, created_at
            FROM services WHERE id = ?
        """, (service_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def get_all_services(self) -> list[dict[str, Any]]:
        rows = self._sql.conn.execute("""
            SELECT id, service_name, authority, documents, fees, duration,
                   online_available, online_url, locations, created_at
            FROM services ORDER BY id
        """).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def clear_services(self) -> None:
        self._sql.conn.execute("DELETE FROM services;")
        self._sql.conn.commit()

    # ── Helper ────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_dict(row) -> dict[str, Any]:
        item = dict(row)
        for field in ("documents", "locations"):
            if isinstance(item.get(field), str):
                try:
                    item[field] = json.loads(item[field])
                except Exception:
                    pass
        if "online_available" in item:
            item["online_available"] = bool(item["online_available"])
        item.pop("embedding", None)
        return item
