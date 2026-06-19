"""
app/core/vector_store.py — Milvus operations: create collection, insert, search.
"""
from __future__ import annotations
import json
from typing import Any

from pymilvus import (
    connections,
    utility,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
)

from conf.config import milvus_cfg
from app.core.embedder import Embedder
from app.core.ingester import Chunk


# ─── Schema fields ────────────────────────────────────────────────────────────
_FIELDS = [
    FieldSchema("chunk_id",    DataType.VARCHAR,        max_length=64,   is_primary=True),
    FieldSchema("source",      DataType.VARCHAR,        max_length=512),
    FieldSchema("page",        DataType.INT64),
    FieldSchema("chunk_index", DataType.INT64),
    FieldSchema("text",        DataType.VARCHAR,        max_length=4096),
    FieldSchema("metadata",    DataType.VARCHAR,        max_length=2048),
    FieldSchema("embedding",   DataType.FLOAT_VECTOR,   dim=milvus_cfg.DIMENSION),
]


class VectorStore:
    """Thin wrapper around a single Milvus collection."""

    def __init__(self) -> None:
        self._connected = False
        self._collection: Collection | None = None

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> None:
        if self._connected:
            return
        connections.connect(
            alias="default",
            host=milvus_cfg.HOST,
            port=milvus_cfg.PORT,
        )
        self._connected = True
        self._ensure_collection()
        print(f"[VectorStore] connected to {milvus_cfg.HOST}:{milvus_cfg.PORT}")

    def _ensure_collection(self) -> None:
        embedder = Embedder()
        # Update dimension dynamically from the loaded model
        _FIELDS[-1] = FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=embedder.dim)

        name = milvus_cfg.COLLECTION
        if not utility.has_collection(name):
            schema = CollectionSchema(_FIELDS, description="FinRAG document chunks")
            self._collection = Collection(name=name, schema=schema)
            self._build_index()
            print(f"[VectorStore] created collection '{name}'")
        else:
            self._collection = Collection(name=name)
            self._collection.load()
            print(f"[VectorStore] loaded existing collection '{name}'")

    def _build_index(self) -> None:
        self._collection.create_index(
            field_name="embedding",
            index_params={
                "index_type": milvus_cfg.INDEX_TYPE,
                "metric_type": milvus_cfg.METRIC_TYPE,
                "params": {"nlist": 128},
            },
        )
        self._collection.load()

    # ── Insert ────────────────────────────────────────────────────────────────

    def insert_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and insert chunks. Returns number inserted."""
        self.connect()
        embedder = Embedder()
        texts = [c.text for c in chunks]
        vectors = embedder.embed(texts)

        data = [
            [c.chunk_id    for c in chunks],
            [c.source      for c in chunks],
            [c.page        for c in chunks],
            [c.chunk_index for c in chunks],
            [c.text[:4000] for c in chunks],
            [json.dumps(c.metadata) for c in chunks],
            vectors.tolist(),
        ]
        self._collection.insert(data)
        self._collection.flush()
        print(f"[VectorStore] inserted {len(chunks)} chunks")
        return len(chunks)

    def collection_stats(self) -> dict:
        self.connect()
        return {
            "name": milvus_cfg.COLLECTION,
            "num_entities": self._collection.num_entities,
        }

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """
        Semantic search. Returns list of dicts with text, source, page, score.
        """
        self.connect()
        k = top_k or milvus_cfg.DIMENSION  # default handled in RAGConfig
        embedder = Embedder()
        query_vec = embedder.embed_one(query).tolist()

        results = self._collection.search(
            data=[query_vec],
            anns_field="embedding",
            param={"metric_type": milvus_cfg.METRIC_TYPE, "params": {"nprobe": 16}},
            limit=k,
            output_fields=["chunk_id", "source", "page", "chunk_index", "text", "metadata"],
        )

        hits = []
        for hit in results[0]:
            hits.append({
                "chunk_id":    hit.entity.get("chunk_id"),
                "source":      hit.entity.get("source"),
                "page":        hit.entity.get("page"),
                "chunk_index": hit.entity.get("chunk_index"),
                "text":        hit.entity.get("text"),
                "metadata":    json.loads(hit.entity.get("metadata", "{}")),
                "score":       hit.distance,
            })
        return hits

    def delete_collection(self) -> None:
        self.connect()
        utility.drop_collection(milvus_cfg.COLLECTION)
        self._collection = None
        print(f"[VectorStore] dropped collection '{milvus_cfg.COLLECTION}'")


# Singleton
vector_store = VectorStore()
