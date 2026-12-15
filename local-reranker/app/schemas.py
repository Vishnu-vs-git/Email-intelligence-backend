"""Pydantic request and response schemas for the local FastEmbed reranker."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RerankDocumentInput(BaseModel):
    id: str = Field(..., min_length=1)
    content: str = Field(...)


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    documents: list[RerankDocumentInput] = Field(..., min_length=1)
    topK: int | None = Field(default=None, ge=1)


class RerankResultItem(BaseModel):
    id: str
    content: str
    score: float
    raw_score: float
    rank: int


class RerankResponse(BaseModel):
    success: bool
    model: str
    results: list[RerankResultItem]
    duration_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool
    device: str
    load_duration_sec: float | None
    error: str | None = None
