"""
main.py — Application entry point.
Run with: python main.py  OR  uvicorn main:app --reload
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from app.api.routes import router
from conf.config import app_cfg

app = FastAPI(
    title="FinRAG",
    description="Financial Retrieval-Augmented Generation API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow frontend dev server (Streamlit / React) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(router, prefix="/api/v1")

# Serve static frontend if built
frontend_dir = Path(__file__).parent / "frontend" / "build"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir / "static")), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(str(frontend_dir / "index.html"))
else:
    @app.get("/")
    def root():
        return {
            "message": "FinRAG API is running!",
            "docs": "/docs",
            "endpoints": {
                "ingest":       "POST /api/v1/ingest",
                "query":        "POST /api/v1/query",
                "query_stream": "POST /api/v1/query/stream",
                "stats":        "GET  /api/v1/stats",
                "reset":        "DELETE /api/v1/collection",
            },
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=app_cfg.HOST,
        port=app_cfg.PORT,
        reload=app_cfg.DEBUG,
    )
