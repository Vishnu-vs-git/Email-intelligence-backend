"""FastAPI application serving local FastEmbed CPU cross-encoder reranking."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response

from app.config import load_settings
from app.reranker import LocalFastEmbedReranker
from app.schemas import HealthResponse, RerankRequest, RerankResponse

settings = load_settings()
reranker = LocalFastEmbedReranker(settings)
_rerank_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        reranker.load()
    except Exception:
        # Leave error recorded on reranker so /health returns 503 explicitly.
        pass
    yield


app = FastAPI(
    title="Local FastEmbed Reranker",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, object]:
    return {
        "service": "local-reranker",
        "version": "0.1.0",
        "backend": "fastembed-onnx",
        "model": settings.model_name,
        "device": "cpu",
        "model_loaded": reranker.is_loaded,
        "endpoints": ["GET /", "GET /health", "POST /rerank"],
    }


@app.get("/health", response_model=HealthResponse)
def health(response: Response) -> HealthResponse:
    if not reranker.is_loaded:
        response.status_code = 503
        return HealthResponse(
            status="error",
            model=settings.model_name,
            model_loaded=False,
            device="cpu",
            load_duration_sec=reranker.load_duration_sec,
            error=reranker.load_error or "Model not loaded",
        )
    return HealthResponse(
        status="ok",
        model=settings.model_name,
        model_loaded=True,
        device="cpu",
        load_duration_sec=reranker.load_duration_sec,
        error=None,
    )


@app.post("/rerank", response_model=RerankResponse)
async def rerank_endpoint(payload: RerankRequest) -> RerankResponse:
    if not reranker.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=reranker.load_error or "Local reranker model is unavailable",
        )

    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    start = time.perf_counter()
    try:
        # Serialize CPU ONNX cross-encoder inference so concurrent queries do not thrash cores.
        async with _rerank_lock:
            results = await asyncio.to_thread(
                reranker.rerank,
                query,
                payload.documents,
                payload.topK,
            )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err

    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return RerankResponse(
        success=True,
        model=settings.model_name,
        results=results,
        duration_ms=duration_ms,
    )
