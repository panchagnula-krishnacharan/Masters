"""Inverted, positional, TF-IDF and BM25 indexes built from scratch."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .preprocess import Preprocessor


@dataclass
class InvertedIndex:
    postings: dict[str, dict[int, int]] = field(default_factory=dict)  # term -> doc -> tf
    doc_len: list[int] = field(default_factory=list)
    n_docs: int = 0

    @classmethod
    def build(cls, token_lists: list[list[str]]) -> "InvertedIndex":
        idx = cls()
        idx.n_docs = len(token_lists)
        idx.doc_len = [len(t) for t in token_lists]
        for doc, tokens in enumerate(token_lists):
            for term, tf in Counter(tokens).items():
                idx.postings.setdefault(term, {})[doc] = tf
        return idx

    def df(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def docs_with(self, term: str) -> set[int]:
        return set(self.postings.get(term, {}))

    def save(self, path: str) -> None:
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "InvertedIndex":
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)


@dataclass
class PositionalIndex:
    positions: dict[str, dict[int, list[int]]] = field(default_factory=dict)
    n_docs: int = 0

    @classmethod
    def build(cls, token_lists: list[list[str]]) -> "PositionalIndex":
        idx = cls(n_docs=len(token_lists))
        for doc, tokens in enumerate(token_lists):
            for pos, term in enumerate(tokens):
                idx.positions.setdefault(term, {}).setdefault(doc, []).append(pos)
        return idx

    def phrase_docs(self, phrase_tokens: list[str]) -> set[int]:
        if not phrase_tokens:
            return set()
        first = self.positions.get(phrase_tokens[0], {})
        if len(phrase_tokens) == 1:
            return set(first)
        out = set()
        for doc, starts in first.items():
            for start in starts:
                if all(
                    start + i in self.positions.get(term, {}).get(doc, ())
                    for i, term in enumerate(phrase_tokens[1:], 1)
                ):
                    out.add(doc)
                    break
        return out

    def save(self, path: str) -> None:
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "PositionalIndex":
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)


class TFIDFIndex:
    """Sublinear TF, smoothed IDF, cosine similarity via inverted postings."""

    def __init__(self, inv: InvertedIndex):
        self.inv = inv
        self.idf = {
            term: math.log((1 + inv.n_docs) / (1 + len(docs))) + 1.0
            for term, docs in inv.postings.items()
        }
        self.norm = [0.0] * inv.n_docs
        for term, docs in inv.postings.items():
            w_idf = self.idf[term]
            for doc, tf in docs.items():
                w = (1 + math.log(tf)) * w_idf
                self.norm[doc] += w * w
        self.norm = [math.sqrt(x) or 1.0 for x in self.norm]

    def search(self, query_tokens: list[str], top_k: int = 10) -> list[tuple[int, float]]:
        scores = defaultdict(float)
        q_tf = Counter(query_tokens)
        q_weights = {}
        for term, tf in q_tf.items():
            if term not in self.inv.postings:
                continue
            q_weights[term] = (1 + math.log(tf)) * self.idf[term]
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
        for term, qw in q_weights.items():
            for doc, tf in self.inv.postings[term].items():
                scores[doc] += qw * (1 + math.log(tf)) * self.idf[term] / (self.norm[doc] * q_norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


class BM25:
    def __init__(self, inv: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        self.inv = inv
        self.k1 = k1
        self.b = b
        self.avgdl = (sum(inv.doc_len) / inv.n_docs) if inv.n_docs else 0.0
        self.idf = {
            term: math.log(1 + (inv.n_docs - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in inv.postings.items()
        }

    def search(self, query_tokens: list[str], top_k: int = 10) -> list[tuple[int, float]]:
        scores = defaultdict(float)
        for term in dict.fromkeys(query_tokens):
            docs = self.inv.postings.get(term)
            if not docs:
                continue
            idf = self.idf[term]
            for doc, tf in docs.items():
                dl = self.inv.doc_len[doc]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[doc] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
