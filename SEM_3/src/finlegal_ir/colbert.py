"""ColBERT-style late interaction (MaxSim) over candidate documents.

Token embeddings come from the same BGE checkpoint; this is an implementation
of the late-interaction scoring rule, used as a reranker over top candidates.
"""
from __future__ import annotations

import numpy as np
import torch

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class ColBERTReranker:
    def __init__(self, model_name: str = MODEL_NAME, max_length: int = 256):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.max_length = max_length

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> list[np.ndarray]:
        batch = self.tok(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].bool()
        return [out[i][mask[i]].numpy() for i in range(len(texts))]

    def score(self, query: str, docs: list[str], batch_size: int = 8) -> list[float]:
        q = self._encode([query])[0]
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        scores: list[float] = []
        for start in range(0, len(docs), batch_size):
            chunk = docs[start : start + batch_size]
            for d in self._encode(chunk):
                d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
                sim = q @ d.T
                scores.append(float(sim.max(axis=1).mean()))
        return scores
