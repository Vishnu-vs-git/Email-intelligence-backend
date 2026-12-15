"""FastEmbed TextCrossEncoder wrapper with startup loading and monotonic score scaling."""

from __future__ import annotations

import math
import time
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import RerankerSettings
from app.schemas import RerankDocumentInput, RerankResultItem


def normalize_logit_to_score(raw_logit: float) -> float:
    """Strictly monotonic sigmoid scaling from cross-encoder logits to [0, 100]."""
    clamped = max(-60.0, min(60.0, float(raw_logit)))
    prob = 1.0 / (1.0 + math.exp(-clamped))
    return round(prob * 100.0, 4)


class LocalFastEmbedReranker:
    """Manages a single CPU TextCrossEncoder instance loaded once at startup."""

    def __init__(self, settings: RerankerSettings) -> None:
        self.settings = settings
        self.model: TextCrossEncoder | None = None
        self.load_duration_sec: float | None = None
        self.load_error: str | None = None

    def load(self) -> None:
        """Initialize the FastEmbed ONNX cross-encoder once for CPU inference."""
        start = time.perf_counter()
        try:
            Path(self.settings.cache_dir).mkdir(parents=True, exist_ok=True)
            self.model = TextCrossEncoder(
                model_name=self.settings.model_name,
                cache_dir=self.settings.cache_dir,
                threads=self.settings.threads,
                cuda=False,
            )
            self.load_duration_sec = round(time.perf_counter() - start, 3)
            self.load_error = None
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.model = None
            self.load_duration_sec = round(time.perf_counter() - start, 3)
            self.load_error = f"{type(exc).__name__}: {exc}"
            raise

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.load_error is None

    def rerank(
        self,
        query: str,
        documents: list[RerankDocumentInput],
        top_k: int | None = None,
    ) -> list[RerankResultItem]:
        """Score query-document pairs and return sorted items preserving original IDs/content."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError(self.load_error or "Reranker model is not loaded")

        seen_ids: set[str] = set()
        for doc in documents:
            if doc.id in seen_ids:
                raise ValueError(f"Duplicate document id supplied: {doc.id}")
            seen_ids.add(doc.id)

        texts = [doc.content for doc in documents]
        raw_scores = [
            float(score)
            for score in self.model.rerank(
                query,
                texts,
                batch_size=self.settings.batch_size,
            )
        ]

        if len(raw_scores) != len(documents):
            raise RuntimeError(
                f"Expected {len(documents)} reranker scores, got {len(raw_scores)}"
            )

        scored = []
        for idx, (doc, raw_score) in enumerate(zip(documents, raw_scores)):
            if not math.isfinite(raw_score):
                raise RuntimeError(f"Non-finite reranker score for id={doc.id}")
            scored.append(
                {
                    "orig_idx": idx,
                    "id": doc.id,
                    "content": doc.content,
                    "raw_score": raw_score,
                    "score": normalize_logit_to_score(raw_score),
                }
            )

        # Preserve relative input order on exact score ties.
        scored.sort(key=lambda item: (-item["raw_score"], item["orig_idx"]))
        limit = len(scored) if top_k is None else min(top_k, len(scored))

        return [
            RerankResultItem(
                id=item["id"],
                content=item["content"],
                score=item["score"],
                raw_score=round(item["raw_score"], 6),
                rank=rank_idx + 1,
            )
            for rank_idx, item in enumerate(scored[:limit])
        ]
