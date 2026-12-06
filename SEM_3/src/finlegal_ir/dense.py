"""Dense retrieval with Sentence-BERT (BGE-small); cosine and dot product."""
from __future__ import annotations

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, doc_ids: list[str]):
        self.emb = embeddings.astype(np.float32)
        self.doc_ids = doc_ids
        self.norms = np.linalg.norm(self.emb, axis=1, keepdims=True)
        self.norms[self.norms == 0] = 1.0

    @classmethod
    def encode(cls, texts: list[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, device="cpu")
        model.max_seq_length = 256  # ~1000 chars per page; halves CPU cost
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

    def search(self, query_vec: np.ndarray, top_k: int = 10, mode: str = "cosine") -> list[tuple[int, float]]:
        q = query_vec.astype(np.float32).reshape(-1)
        if mode == "cosine":
            scores = (self.emb @ q) / (self.norms[:, 0] * (np.linalg.norm(q) or 1.0))
        elif mode == "dot":
            scores = self.emb @ q
        else:
            raise ValueError(mode)
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def save(self, path: str) -> None:
        np.savez_compressed(path, emb=self.emb, doc_ids=np.array(self.doc_ids))

    @classmethod
    def load(cls, path: str) -> "DenseIndex":
        z = np.load(path, allow_pickle=True)
        return cls(z["emb"], list(z["doc_ids"]))


def encode_query(query: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return model.encode([QUERY_PREFIX + query], convert_to_numpy=True)[0]


def rrf_fuse(rankings: list[list[int]], k: int = 60, top_k: int = 10) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def weighted_fuse(
    rankings: list[list[tuple[int, float]]], weights: list[float], top_k: int = 10
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        if not ranking:
            continue
        hi = max(s for _, s in ranking) or 1.0
        lo = min(s for _, s in ranking)
        span = (hi - lo) or 1.0
        for doc, score in ranking:
            scores[doc] = scores.get(doc, 0.0) + weight * (score - lo) / span
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
