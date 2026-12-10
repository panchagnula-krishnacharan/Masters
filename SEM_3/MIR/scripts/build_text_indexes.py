"""Build inverted + positional indexes from docs.jsonl."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.indexes import InvertedIndex, PositionalIndex
from finlegal_ir.preprocess import Preprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")


def load_documents(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def build_indexes(docs: list[dict], prep: Preprocessor) -> tuple[InvertedIndex, PositionalIndex]:
    inverted = InvertedIndex.build([prep.tokens(doc["text"]) for doc in docs])
    positional = PositionalIndex.build(
        [prep.tokens(doc["text"], keep_stopwords=True) for doc in docs]
    )
    return inverted, positional


def main() -> int:
    docs = load_documents(os.path.join(PROC, "docs.jsonl"))
    os.makedirs(IDX, exist_ok=True)
    prep = Preprocessor(stem=True, lemma=False)
    t0 = time.time()
    inv, pos = build_indexes(docs, prep)
    print(f"indexed {len(docs)} docs in {time.time()-t0:.1f}s", flush=True)
    inv.save(os.path.join(IDX, "inverted.pkl"))
    print(f"inverted: {len(inv.postings)} terms", flush=True)
    pos.save(os.path.join(IDX, "positional.pkl"))
    print(f"positional: {len(pos.positions)} terms", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
