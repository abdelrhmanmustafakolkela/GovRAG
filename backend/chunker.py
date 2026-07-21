# === FILE: backend/chunker.py ===
"""
Chunker + Vector Store
======================
- يقسّم كل خدمة حكومية لـ chunks صغيرة (نصية)
- يحوّل كل chunk لـ embedding ويحفظه كـ Vector DB (ChromaDB)
- يدعم batch insert و incremental update

Chunk Strategy:
  كل خدمة → 3-4 chunks:
    chunk_0: اسم الخدمة + الجهة + المحافظات
    chunk_1: المستندات المطلوبة
    chunk_2: الرسوم + المدة + أونلاين أم لا
    chunk_3: نص موحّد (full_text) لـ BM25
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

CHROMA_PATH = "chroma_db"


@dataclass
class Chunk:
    """وحدة النص بعد التقسيم."""
    chunk_id:   str              # "{service_id}_c{n}"
    service_id: int
    text:       str              # النص الخام للـ chunk
    chunk_type: str              # identity | documents | fees_meta | full_text
    metadata:   dict = field(default_factory=dict)


# ── Chunk Builder ─────────────────────────────────────────────────────

def build_chunks(service: dict[str, Any]) -> list[Chunk]:
    """
    يقسّم قاموس خدمة واحدة لـ 4 chunks.
    service يجب أن يحتوي على: id, service_name, authority, documents,
                                fees, duration, online_available, online_url, locations
    """
    sid = service["id"]
    name = service.get("service_name", "")
    authority = service.get("authority", "")
    docs = service.get("documents", [])
    fees = service.get("fees")
    duration = service.get("duration", "")
    online = service.get("online_available", False)
    online_url = service.get("online_url", "")
    locations = service.get("locations", [])

    # ── الـ locations كنص واحد ──────────────────────────────────────
    locs_text = " | ".join(locations) if isinstance(locations, list) else str(locations)

    # ── chunk 0: هوية الخدمة ─────────────────────────────────────────
    c0 = Chunk(
        chunk_id=f"{sid}_c0",
        service_id=sid,
        text=f"خدمة: {name}\nالجهة: {authority}\nالمواقع: {locs_text}",
        chunk_type="identity",
        metadata={
            "service_name": name,
            "authority": authority,
            "service_id": sid,
            "chunk_type": "identity",
        },
    )

    # ── chunk 1: المستندات المطلوبة ───────────────────────────────────
    docs_list = docs if isinstance(docs, list) else [docs]
    docs_text = "\n".join(f"- {d}" for d in docs_list) if docs_list else "لا توجد مستندات محددة"
    c1 = Chunk(
        chunk_id=f"{sid}_c1",
        service_id=sid,
        text=f"المستندات المطلوبة لخدمة ({name}):\n{docs_text}",
        chunk_type="documents",
        metadata={"service_id": sid, "chunk_type": "documents", "service_name": name},
    )

    # ── chunk 2: رسوم + مدة + أونلاين ────────────────────────────────
    fees_str = "مجاناً" if fees == 0 else (f"{fees} جنيه" if fees else "غير محدد")
    online_str = f"متاح أونلاين على: {online_url}" if online and online_url else ("متاح أونلاين" if online else "غير متاح أونلاين")
    c2 = Chunk(
        chunk_id=f"{sid}_c2",
        service_id=sid,
        text=f"تفاصيل خدمة ({name}):\nالرسوم: {fees_str}\nالمدة: {duration or 'غير محدد'}\n{online_str}",
        chunk_type="fees_meta",
        metadata={
            "service_id": sid,
            "chunk_type": "fees_meta",
            "fees": fees or 0,
            "online_available": int(online),
            "service_name": name,
        },
    )

    # ── chunk 3: full_text موحّد (لـ BM25) ──────────────────────────
    full = (
        f"{name} {authority} {locs_text} "
        f"{' '.join(docs_list)} "
        f"{fees_str} {duration or ''} {online_str}"
    )
    c3 = Chunk(
        chunk_id=f"{sid}_c3",
        service_id=sid,
        text=full,
        chunk_type="full_text",
        metadata={"service_id": sid, "chunk_type": "full_text", "service_name": name},
    )

    return [c0, c1, c2, c3]


# ── Vector Store (ChromaDB) ───────────────────────────────────────────

class VectorStore:
    """
    يدير ChromaDB كـ Vector DB.
    كل chunk يُخزّن مع embedding + metadata.
    """

    COLLECTION = "gov_services_v7"

    def __init__(self, persist_path: str = CHROMA_PATH):
        self._client = chromadb.PersistentClient(
            path=persist_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        logger.info(f"VectorStore ready — collection='{self.COLLECTION}' | docs={self._col.count()}")

    # ── Insert ──────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """يضيف أو يُحدّث chunks مع embeddings."""
        if not chunks:
            return
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        logger.debug(f"Upserted {len(chunks)} chunks.")

    def upsert_services(self, services: list[dict], embedder) -> int:
        """
        يأخذ list من الخدمات، يقسّمها لـ chunks، يحسب embeddings، ويخزّنهم.
        Returns: عدد الـ chunks المضافة.
        """
        all_chunks: list[Chunk] = []
        for svc in services:
            all_chunks.extend(build_chunks(svc))

        if not all_chunks:
            return 0

        texts = [c.text for c in all_chunks]
        embeddings = embedder.encode_batch(texts)

        # batch upsert كل 500 chunk
        batch_size = 500
        for i in range(0, len(all_chunks), batch_size):
            self.upsert_chunks(all_chunks[i:i + batch_size], embeddings[i:i + batch_size])

        logger.info(f"VectorStore upserted {len(all_chunks)} chunks from {len(services)} services.")
        return len(all_chunks)

    # ── Query ───────────────────────────────────────────────────────

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[dict[str, Any]]:
        """
        بحث بـ cosine similarity في ChromaDB.
        يرجع list of dicts: {chunk_id, service_id, text, score, metadata}
        """
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, max(1, self._col.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self._col.query(**kwargs)

        results = []
        if not res["ids"] or not res["ids"][0]:
            return results

        for cid, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            # ChromaDB cosine distance → similarity = 1 - distance
            score = round(1.0 - float(dist), 4)
            results.append({
                "chunk_id":   cid,
                "service_id": meta.get("service_id"),
                "text":       doc,
                "score":      score,
                "metadata":   meta,
            })

        return results

    def count(self) -> int:
        return self._col.count()

    def clear(self) -> None:
        """احذف كل الـ chunks (لإعادة البناء)."""
        self._client.delete_collection(self.COLLECTION)
        self._col = self._client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("VectorStore cleared.")
