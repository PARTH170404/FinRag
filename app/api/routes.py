"""
app/api/routes.py — FastAPI endpoints: /ingest, /query, /query/stream, /stats
"""
from __future__ import annotations
import json
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from conf.config import app_cfg
from app.core.ingester import ingest_file
from app.core.vector_store import vector_store
from app.core import rag_pipeline

router = APIRouter()

# ─── Request / Response models ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    num_retrieved: int
    num_reranked: int


class IngestResponse(BaseModel):
    filename: str
    chunks_inserted: int
    message: str


# ─── Endpoints ───────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """Upload a PDF or .txt file and add it to the knowledge base."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, and MD files are supported.")

    # Save upload to disk
    app_cfg.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = app_cfg.UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    with save_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        chunks = ingest_file(save_path, metadata={"original_name": file.filename})
        n = vector_store.insert_chunks(chunks)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        filename=file.filename,
        chunks_inserted=n,
        message=f"Successfully ingested {n} chunks from '{file.filename}'.",
    )


@router.post("/query", response_model=QueryResponse)
async def query_docs(req: QueryRequest):
    """Ask a question and get an answer with sources."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = rag_pipeline.query(req.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/stream")
async def query_stream(req: QueryRequest):
    """Ask a question and get a streaming response (SSE)."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    def event_generator():
        try:
            for event in rag_pipeline.query_stream(req.question):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/stats")
async def stats():
    """Return collection statistics."""
    try:
        return vector_store.collection_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/collection")
async def reset_collection():
    """⚠️  Drop the Milvus collection (deletes all data)."""
    try:
        vector_store.delete_collection()
        return {"message": "Collection dropped. It will be recreated on the next ingest."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
