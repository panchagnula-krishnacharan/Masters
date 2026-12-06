"""Cross-encoder reranking for the two-stage pipeline."""
from __future__ import annotations

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = MODEL_NAME, max_length: int = 256):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)

    def rerank(
        self, query: str, candidates: list[int], texts: list[str], top_k: int = 10
    ) -> list[tuple[int, float]]:
        if not candidates:
            return []
        pairs = [(query, texts[d]) for d in candidates]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda x: (-x[1], x[0]))
        return [(int(d), float(s)) for d, s in ranked[:top_k]]
