"""Text normalization, tokenization, stopwords, stemming/lemmatization."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from nltk.data import path as nltk_data_paths
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer

NEGATIONS = {"no", "not", "nor", "never", "without", "none"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'\-][a-z0-9]+)*")
LOCAL_NLTK_DATA = str(Path(__file__).resolve().parents[2] / "data" / "nltk_data")
if LOCAL_NLTK_DATA not in nltk_data_paths:
    nltk_data_paths.append(LOCAL_NLTK_DATA)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    return text.lower()


def raw_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def get_stopwords() -> set[str]:
    try:
        words = set(nltk_stopwords.words("english"))
    except LookupError as exc:
        raise LookupError(
            "Install the English stopwords with "
            "'python -m nltk.downloader -d data/nltk_data stopwords'."
        ) from exc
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
        if self.remove_stopwords and not self.keep_negations:
            self._stop.update(NEGATIONS)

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
