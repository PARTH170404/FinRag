"""
conf/config.py — Central configuration loaded from .env
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class MilvusConfig:
    HOST: str = os.getenv("MILVUS_HOST", "localhost")
    PORT: int = int(os.getenv("MILVUS_PORT", 19530))
    COLLECTION: str = os.getenv("MILVUS_COLLECTION", "finrag_docs")
    DIMENSION: int = 384          # all-MiniLM-L6-v2 output dim
    INDEX_TYPE: str = "IVF_FLAT"
    METRIC_TYPE: str = "IP"       # Inner Product (cosine after normalisation)


class EmbeddingConfig:
    PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "sentence_transformers")
    MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    MODEL_PATH: str | None = os.getenv("EMBEDDING_MODEL_PATH")


class RerankerConfig:
    PROVIDER: str = os.getenv("RERANKER_PROVIDER", "cross_encoder")
    MODEL: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    MODEL_PATH: str | None = os.getenv("RERANKER_MODEL_PATH")


class LLMConfig:
    PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", 1000))


class RAGConfig:
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 512))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 64))
    TOP_K_RETRIEVE: int = int(os.getenv("TOP_K_RETRIEVE", 20))
    TOP_N_RERANK: int = int(os.getenv("TOP_N_RERANK", 5))


class AppConfig:
    HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("APP_PORT", 8000))
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = BASE_DIR / "data" / "uploads"
    PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"


# Singleton instances
milvus_cfg = MilvusConfig()
embed_cfg = EmbeddingConfig()
rerank_cfg = RerankerConfig()
llm_cfg = LLMConfig()
rag_cfg = RAGConfig()
app_cfg = AppConfig()
