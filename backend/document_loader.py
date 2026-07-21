# === FILE: backend/document_loader.py ===
"""
Document Loader
===============
يحمّل ويُعالج المستندات الخارجية ويحوّلها لـ services قابلة للـ index.

المصادر المدعومة:
  - JSON / JSONL   ← البيانات المنظّمة (الاستخدام الأساسي)
  - PDF            ← تستخرج النص وتبني service record
  - Plain Text     ← نص حر يُحوَّل لـ service record
  - CSV            ← جدول خدمات

Pipeline:
  raw file → parse → normalize → validate → ServiceRecord
"""

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


@dataclass
class ServiceRecord:
    """تمثيل موحّد لخدمة حكومية قبل الـ insert."""
    service_name:     str
    authority:        str
    documents:        list[str]     = field(default_factory=list)
    fees:             int | None    = None
    duration:         str           = ""
    online_available: bool          = False
    online_url:       str           = ""
    locations:        list[str]     = field(default_factory=list)
    raw_source:       str           = ""   # اسم الملف الأصلي

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw_source", None)
        return d

    def is_valid(self) -> bool:
        return bool(self.service_name.strip() and self.authority.strip())


# ══════════════════════════════════════════════════════════════════════
#  Loaders
# ══════════════════════════════════════════════════════════════════════

class JSONLoader:
    """يحمّل خدمات من JSON أو JSONL."""

    def load(self, path: str | Path) -> list[ServiceRecord]:
        path = Path(path)
        records: list[ServiceRecord] = []

        if path.suffix == ".jsonl":
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            obj = json.loads(line)
                            r = self._parse(obj, path.name)
                            if r.is_valid():
                                records.append(r)
                        except Exception as e:
                            logger.warning(f"JSONL parse error: {e}")
        else:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            items = data if isinstance(data, list) else [data]
            for obj in items:
                r = self._parse(obj, path.name)
                if r.is_valid():
                    records.append(r)

        logger.info(f"JSONLoader: loaded {len(records)} records from {path.name}")
        return records

    @staticmethod
    def _parse(obj: dict[str, Any], source: str) -> ServiceRecord:
        docs = obj.get("documents", obj.get("required_documents", []))
        if isinstance(docs, str):
            docs = [d.strip() for d in docs.split("،") if d.strip()]

        locs = obj.get("locations", obj.get("governorates", []))
        if isinstance(locs, str):
            locs = [l.strip() for l in locs.split("،") if l.strip()]

        fees = obj.get("fees", obj.get("fee", obj.get("cost")))
        if isinstance(fees, str):
            m = re.search(r"\d+", fees)
            fees = int(m.group()) if m else None

        return ServiceRecord(
            service_name=obj.get("service_name", obj.get("name", "")).strip(),
            authority=obj.get("authority", obj.get("ministry", obj.get("org", ""))).strip(),
            documents=docs if isinstance(docs, list) else [],
            fees=fees,
            duration=str(obj.get("duration", obj.get("processing_time", ""))),
            online_available=bool(obj.get("online_available", obj.get("online", False))),
            online_url=obj.get("online_url", obj.get("url", "")),
            locations=locs if isinstance(locs, list) else [],
            raw_source=source,
        )


class CSVLoader:
    """يحمّل من CSV بأعمدة متعارف عليها."""

    REQUIRED = {"service_name", "authority"}

    def load(self, path: str | Path) -> list[ServiceRecord]:
        path = Path(path)
        records: list[ServiceRecord] = []

        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers = set(reader.fieldnames or [])
            if not self.REQUIRED.issubset(headers):
                logger.error(f"CSV missing required columns: {self.REQUIRED - headers}")
                return []

            for row in reader:
                r = ServiceRecord(
                    service_name=row.get("service_name", "").strip(),
                    authority=row.get("authority", "").strip(),
                    documents=[d.strip() for d in row.get("documents", "").split("،") if d.strip()],
                    fees=int(row["fees"]) if row.get("fees", "").isdigit() else None,
                    duration=row.get("duration", ""),
                    online_available=row.get("online_available", "").lower() in ("1", "true", "yes", "نعم"),
                    online_url=row.get("online_url", ""),
                    locations=[l.strip() for l in row.get("locations", "").split("،") if l.strip()],
                    raw_source=path.name,
                )
                if r.is_valid():
                    records.append(r)

        logger.info(f"CSVLoader: loaded {len(records)} records from {path.name}")
        return records


class PDFLoader:
    """يستخرج نص من PDF ويبني service record."""

    def load(self, path: str | Path, authority: str = "غير محدد") -> list[ServiceRecord]:
        path = Path(path)
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
        except ImportError:
            logger.error("pypdf not installed. pip install pypdf")
            return []
        except Exception as e:
            logger.error(f"PDF read error: {e}")
            return []

        # استخراج بسيط
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        service_name = lines[0] if lines else path.stem

        # ابحث عن الرسوم
        fees = None
        for line in lines:
            m = re.search(r"(\d+)\s*جنيه", line)
            if m:
                fees = int(m.group(1))
                break

        record = ServiceRecord(
            service_name=service_name,
            authority=authority,
            documents=[],
            fees=fees,
            duration="",
            raw_source=path.name,
        )
        logger.info(f"PDFLoader: loaded 1 record from {path.name}")
        return [record] if record.is_valid() else []


# ══════════════════════════════════════════════════════════════════════
#  Document Loader (Facade)
# ══════════════════════════════════════════════════════════════════════

class DocumentLoader:
    """
    Dispatch loader حسب امتداد الملف.
    يمكن استخدامه مع DataLayer لـ bulk insert.
    """

    _loaders = {
        ".json":  JSONLoader(),
        ".jsonl": JSONLoader(),
        ".csv":   CSVLoader(),
    }

    def load(self, path: str | Path) -> list[ServiceRecord]:
        path = Path(path)
        ext = path.suffix.lower()

        if ext == ".pdf":
            return PDFLoader().load(path)
        loader = self._loaders.get(ext)
        if loader:
            return loader.load(path)

        logger.warning(f"DocumentLoader: unsupported file type '{ext}'")
        return []

    def load_and_insert(self, path: str | Path, data_layer) -> int:
        """يحمّل الملف ويُدخل الخدمات في قاعدة البيانات. Returns عدد الخدمات."""
        records = self.load(path)
        count = 0
        for rec in records:
            try:
                data_layer.insert_service(rec.to_dict())
                count += 1
            except Exception as e:
                logger.error(f"Insert failed for '{rec.service_name}': {e}")
        logger.info(f"DocumentLoader.load_and_insert: {count}/{len(records)} inserted.")
        return count

    def load_directory(self, dir_path: str | Path) -> Iterator[ServiceRecord]:
        """يحمّل كل الملفات المدعومة من folder."""
        dir_path = Path(dir_path)
        for f in dir_path.iterdir():
            if f.suffix.lower() in (".json", ".jsonl", ".csv", ".pdf"):
                yield from self.load(f)
