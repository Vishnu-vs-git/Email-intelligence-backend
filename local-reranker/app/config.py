"""Configuration for the local FastEmbed cross-encoder reranking service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = BASE_DIR / ".cache" / "fastembed"


@dataclass(frozen=True)
class RerankerSettings:
    model_name: str
    cache_dir: str
    host: str
    port: int
    batch_size: int
    threads: int | None


def load_settings() -> RerankerSettings:
    model_name = os.getenv(
        "RERANKER_MODEL_NAME",
        "jinaai/jina-reranker-v1-turbo-en",
    ).strip() or "jinaai/jina-reranker-v1-turbo-en"

    raw_cache = os.getenv("FASTEMBED_CACHE_PATH", "").strip()
    cache_dir = raw_cache if raw_cache else str(DEFAULT_CACHE_DIR)

    host = os.getenv("RERANKER_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("RERANKER_PORT", "8001"))
    batch_size = max(1, int(os.getenv("RERANKER_BATCH_SIZE", "16")))

    raw_threads = os.getenv("RERANKER_THREADS", "").strip()
    threads = int(raw_threads) if raw_threads else None

    return RerankerSettings(
        model_name=model_name,
        cache_dir=cache_dir,
        host=host,
        port=port,
        batch_size=batch_size,
        threads=threads,
    )
