"""
app/core/rag_pipeline.py — Orchestrates retrieve → rerank → generate.
"""
from __future__ import annotations
from typing import Iterator
from conf.config import rag_cfg
from app.core.vector_store import vector_store
from app.core.reranker import reranker
from app.core import llm as llm_module


def query(user_question: str) -> dict:
    """
    Full RAG pipeline (non-streaming).

    Returns:
        {
          "answer": str,
          "sources": [{"source", "page", "text", "score"}],
          "num_retrieved": int,
          "num_reranked": int,
        }
    """
    # Step 1: Retrieve top-K from Milvus
    hits = vector_store.search(user_question, top_k=rag_cfg.TOP_K_RETRIEVE)

    # Step 2: Rerank to top-N
    ranked = reranker.rerank(user_question, hits, top_n=rag_cfg.TOP_N_RERANK)

    # Step 3: Generate answer
    answer = llm_module.generate(user_question, ranked)

    sources = [
        {
            "source": h["source"],
            "page":   h["page"] + 1,
            "text":   h["text"][:300] + "..." if len(h["text"]) > 300 else h["text"],
            "score":  round(h.get("rerank_score", h.get("score", 0.0)), 4),
        }
        for h in ranked
    ]

    return {
        "answer":        answer,
        "sources":       sources,
        "num_retrieved": len(hits),
        "num_reranked":  len(ranked),
    }


def query_stream(user_question: str):
    """
    Streaming version. Yields:
      - {"type": "sources", "data": [...]}  first
      - {"type": "token",   "data": str}    then one per LLM token
      - {"type": "done"}                    at the end
    """
    hits   = vector_store.search(user_question, top_k=rag_cfg.TOP_K_RETRIEVE)
    ranked = reranker.rerank(user_question, hits, top_n=rag_cfg.TOP_N_RERANK)

    sources = [
        {
            "source": h["source"],
            "page":   h["page"] + 1,
            "text":   h["text"][:300] + "..." if len(h["text"]) > 300 else h["text"],
            "score":  round(h.get("rerank_score", h.get("score", 0.0)), 4),
        }
        for h in ranked
    ]

    yield {"type": "sources", "data": sources}

    for token in llm_module.generate_stream(user_question, ranked):
        yield {"type": "token", "data": token}

    yield {"type": "done"}
