"""Boolean retrieval: AND, OR, NOT, parentheses, quoted phrases."""
from __future__ import annotations

import re

from .indexes import InvertedIndex, PositionalIndex
from .preprocess import Preprocessor

TOKEN_RE = re.compile(r'"[^"]*"|[()]|[^\s()"]+|"')


class BooleanRetriever:
    def __init__(self, inv: InvertedIndex, pos: PositionalIndex, prep: Preprocessor):
        self.inv = inv
        self.pos = pos
        self.prep = prep
        self.all_docs = set(range(inv.n_docs))

    def search(self, query: str) -> list[int]:
        tokens = TOKEN_RE.findall(query)
        if not tokens:
            return []
        if '"' in tokens:
            raise ValueError("unclosed quote")
        self.tokens = tokens
        self.i = 0
        result = self._or()
        if self.i != len(tokens):
            raise ValueError(f"unexpected token: {tokens[self.i]}")
        return sorted(result)

    def _peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _take(self) -> str:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _or(self) -> set[int]:
        left = self._and()
        while (self._peek() or "").upper() == "OR":
            self._take()
            right = self._and()
            left |= right
        return left

    def _and(self) -> set[int]:
        left = self._not()
        while True:
            tok = self._peek()
            if tok is None or tok.upper() == "OR" or tok == ")":
                return left
            if tok.upper() == "AND":
                self._take()
            right = self._not()  # bare adjacency means AND
            left &= right

    def _not(self) -> set[int]:
        if (self._peek() or "").upper() == "NOT":
            self._take()
            return self.all_docs - self._not()
        return self._atom()

    def _atom(self) -> set[int]:
        next_token = self._peek()
        if next_token is None or next_token == ")" or next_token.upper() in {"AND", "OR"}:
            raise ValueError(f"expected a search term, phrase, or group; found {next_token or 'end of query'}")
        tok = self._take()
        if tok == "(":
            val = self._or()
            if self._peek() != ")":
                raise ValueError("missing )")
            self._take()
            return val
        if tok.startswith('"'):
            phrase = tok[1:-1]
            return self.pos.phrase_docs(self.prep.tokens(phrase, keep_stopwords=True))
        term = self.prep.tokens(tok)
        if not term:
            return set()
        return set.intersection(*(self.inv.docs_with(word) for word in term))
