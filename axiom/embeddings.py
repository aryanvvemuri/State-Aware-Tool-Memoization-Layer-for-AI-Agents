"""Embedding generation and cosine similarity for Axiom.

The similarity threshold was calibrated for the SentenceTransformers model
(`scripts/calibrate_threshold.py`). If the model cannot be loaded, the engine says so
loudly (one WARNING naming the cause), reports `backend == "fallback"`, and the cache
degrades to *exact* matching of normalized semantic text instead of trusting an
uncalibrated similarity score. Set `AXIOM_REQUIRE_MODEL=1` to fail hard instead.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from typing import List, Optional

import numpy as np

# Point to local workspace cache if present for offline execution
_local_hf = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".hf_cache"))
if os.path.exists(_local_hf):
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = _local_hf
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from axiom.config import DEFAULT_EMBEDDING_MODEL, EMBEDDING_CACHE_SIZE, REQUIRE_MODEL

logger = logging.getLogger(__name__)

BACKEND_MODEL = "model"
BACKEND_FALLBACK = "fallback"


class EmbeddingModelUnavailable(RuntimeError):
    pass


class EmbeddingEngine:
    """Lazily loads the SentenceTransformer model; bounded LRU cache of embeddings."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_size: int = EMBEDDING_CACHE_SIZE,
        require_model: Optional[bool] = None,
    ):
        self.model_name = model_name or os.getenv("AXIOM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.cache_size = max(0, int(cache_size))
        self.require_model = REQUIRE_MODEL if require_model is None else require_model
        self._model = None
        self._load_attempted = False
        self._load_error: Optional[str] = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: "OrderedDict[str, List[float]]" = OrderedDict()

    # -- model lifecycle -------------------------------------------------------------------

    def load(self):
        """Load the model (idempotent). Returns the model or None if unavailable."""
        if self._load_attempted:
            if self._model is None and self.require_model:
                raise EmbeddingModelUnavailable(self._load_error or "model unavailable")
            return self._model
        with self._load_lock:
            if not self._load_attempted:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
                except Exception as e:  # noqa: BLE001 - any failure means "no model"
                    self._model = None
                    self._load_error = f"{type(e).__name__}: {e}"
                    if self.require_model:
                        self._load_attempted = True
                        raise EmbeddingModelUnavailable(
                            f"AXIOM_REQUIRE_MODEL=1 and embedding model '{self.model_name}' failed to load: "
                            f"{self._load_error}"
                        ) from e
                    logger.warning(
                        "Embedding model '%s' could not be loaded (%s). Semantic arguments will be matched "
                        "EXACTLY (after normalization) instead of by similarity; the calibrated threshold "
                        "does not apply. Set AXIOM_REQUIRE_MODEL=1 to fail instead.",
                        self.model_name,
                        self._load_error,
                    )
                self._load_attempted = True
        if self._model is None and self.require_model:
            raise EmbeddingModelUnavailable(self._load_error or "model unavailable")
        return self._model

    # Backwards-compatible name used by scripts.
    def _get_model(self):
        return self.load()

    @property
    def backend(self) -> str:
        """'model' if the SentenceTransformer is loaded, else 'fallback'. Loads on first access."""
        return BACKEND_MODEL if self.load() is not None else BACKEND_FALLBACK

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def info(self) -> dict:
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "load_error": self._load_error,
            "cache_entries": len(self._cache),
            "cache_size": self.cache_size,
        }

    # -- embedding -------------------------------------------------------------------------

    def embed(self, text: str) -> Optional[List[float]]:
        """Normalized embedding vector, or None when the model is unavailable."""
        cleaned = (text or "").strip()
        with self._cache_lock:
            hit = self._cache.get(cleaned)
            if hit is not None:
                self._cache.move_to_end(cleaned)
                return hit
        model = self.load()
        if model is None:
            return None
        with self._encode_lock:
            vec = model.encode(cleaned, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        res = vec.tolist()
        if self.cache_size:
            with self._cache_lock:
                self._cache[cleaned] = res
                self._cache.move_to_end(cleaned)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return res

    @staticmethod
    def cosine_similarity(v1: List[float], v2: List[float]) -> float:
        """Compute cosine similarity between two vector lists."""
        a = np.array(v1, dtype=np.float32)
        b = np.array(v2, dtype=np.float32)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        sim = float(np.dot(a, b)) / float(norm_a * norm_b)
        return max(-1.0, min(1.0, sim))
