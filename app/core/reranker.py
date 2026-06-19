"""
app/core/reranker.py — Re-rank retrieved chunks for better relevance.

Supports:
  - cross_encoder  (sentence-transformers CrossEncoder, default)
  - bce            (BCE reranker from ModelScope)
"""
from __future__ import annotations
from conf.config import rerank_cfg


class Reranker:
    _instance: "Reranker | None" = None

    def __new__(cls) -> "Reranker":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def _load(self) -> None:
        if self._loaded:
            return
        provider = rerank_cfg.PROVIDER

        if provider == "cross_encoder":
            from sentence_transformers import CrossEncoder
            model_name = rerank_cfg.MODEL_PATH or rerank_cfg.MODEL
            self._model = CrossEncoder(model_name)
        elif provider == "bce":
            from BCEmbedding import RerankerModel
            self._model = RerankerModel(
                model_name_or_path=rerank_cfg.MODEL_PATH or rerank_cfg.MODEL
            )
        else:
            raise ValueError(f"Unknown reranker provider: {provider}")

        self._provider = provider
        self._loaded = True
        print(f"[Reranker] loaded {provider}")

    def rerank(self, query: str, hits: list[dict], top_n: int = 5) -> list[dict]:
        """
        Re-score hits and return top_n sorted by descending relevance.
        Each hit dict must have a 'text' key.
        """
        if not hits:
            return hits

        self._load()
        pairs = [(query, h["text"]) for h in hits]

        if self._provider == "cross_encoder":
            scores = self._model.predict(pairs).tolist()
        elif self._provider == "bce":
            scores = self._model.compute_score(pairs)

        # Attach rerank score to each hit
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)

        # Sort by rerank_score descending, keep top_n
        ranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
        return ranked[:top_n]


reranker = Reranker()
