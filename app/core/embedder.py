"""
app/core/embedder.py — Embedding model wrapper.

Supports:
  - sentence_transformers (default, easy to set up)
  - bce  (BCE embedding from ModelScope, same interface)
"""
from __future__ import annotations
import numpy as np
from conf.config import embed_cfg


class Embedder:
    """Singleton embedding model. Call embed() to get normalised vectors."""

    _instance: "Embedder | None" = None

    def __new__(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def _load(self) -> None:
        if self._loaded:
            return
        provider = embed_cfg.PROVIDER

        if provider == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            model_name = embed_cfg.MODEL_PATH or embed_cfg.MODEL
            self._model = SentenceTransformer(model_name)
            self._dim = self._model.get_sentence_embedding_dimension()

        elif provider == "bce":
            # pip install BCEmbedding
            from BCEmbedding import EmbeddingModel
            self._model = EmbeddingModel(
                model_name_or_path=embed_cfg.MODEL_PATH or embed_cfg.MODEL
            )
            self._dim = 768  # BCE base dimension

        else:
            raise ValueError(f"Unknown embedding provider: {provider}")

        self._loaded = True
        print(f"[Embedder] loaded {provider} | dim={self._dim}")

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return normalised float32 vectors, shape (N, dim)."""
        self._load()
        provider = embed_cfg.PROVIDER

        if provider == "sentence_transformers":
            vecs = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
            )
        elif provider == "bce":
            vecs = self._model.encode(texts)
            # Normalise manually
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-9)

        return np.array(vecs, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        """Convenience: embed a single string, returns shape (dim,)."""
        return self.embed([text])[0]
