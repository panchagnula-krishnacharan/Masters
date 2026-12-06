"""Text normalization, tokenization, stopwords, stemming/lemmatization."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer

NEGATIONS = {"no", "not", "nor", "never", "without", "none"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'\-][a-z0-9]+)*")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    return text.lower()


def raw_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def get_stopwords() -> set[str]:
    try:
        words = set(nltk_stopwords.words("english"))
    except LookupError:
        from nltk.data import find

        find("corpora/stopwords")
        raise
    return words - NEGATIONS


@dataclass
class Preprocessor:
    """Configurable pipeline; `stem` and `lemma` are compared as an ablation."""

    stem: bool = True
    lemma: bool = False
    remove_stopwords: bool = True
    keep_negations: bool = True

    def __post_init__(self) -> None:
        self._stemmer = SnowballStemmer("english") if self.stem else None
        self._lemmatizer = WordNetLemmatizer() if self.lemma else None
        self._stop = get_stopwords() if self.remove_stopwords else set()

    def token(self, word: str) -> str:
        if self._lemmatizer is not None:
            word = self._lemmatizer.lemmatize(word)
        if self._stemmer is not None:
            word = self._stemmer.stem(word)
        return word

    def tokens(self, text: str, keep_stopwords: bool = False) -> list[str]:
        out = []
        for word in raw_tokens(text):
            if not keep_stopwords and word in self._stop:
                continue
            out.append(self.token(word))
        return out

    def query_tokens(self, text: str) -> list[str]:
        return self.tokens(text)
