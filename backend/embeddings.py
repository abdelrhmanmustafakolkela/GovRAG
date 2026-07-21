# === FILE: backend/embeddings.py ===
"""
Embedding generator using a multilingual sentence-transformer model.
Supports Arabic text with built-in normalization for common diacritics and letter variants.
"""

import re
import logging
from typing import Optional
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"


class EmbeddingGenerator:
    """
    Generates dense vector embeddings for Arabic (and multilingual) text.
    The model is loaded once and cached for the lifetime of the instance.
    """

    _model: Optional[SentenceTransformer] = None

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._load_model()

    def _load_model(self) -> None:
        if EmbeddingGenerator._model is None:
            logger.info(f"Loading embedding model: {self.model_name} ...")
            EmbeddingGenerator._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded and cached.")

    @staticmethod
    def normalize_arabic(text: str) -> str:
        text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
        text = re.sub(r"[أإآٱ]", "ا", text)
        text = re.sub(r"ى", "ي", text)
        text = re.sub(r"ة", "ه", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text: str) -> list[float]:
        """Return a 768-dim L2-normalised embedding for the given text."""
        normalized = self.normalize_arabic(text)
        embedding = EmbeddingGenerator._model.encode(
            normalized,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch-encode a list of texts."""
        normalized = [self.normalize_arabic(t) for t in texts]
        embeddings = EmbeddingGenerator._model.encode(
            normalized,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return [e.tolist() for e in embeddings]
