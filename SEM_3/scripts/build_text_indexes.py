"""Build inverted + positional indexes from docs.jsonl."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.indexes import InvertedIndex, PositionalIndex
from finlegal_ir.preprocess import Preprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")


def main() -> int:
    os.makedirs(IDX, exist_ok=True)
    docs = [json.loads(line) for line in open(os.path.join(PROC, "docs.jsonl"), encoding="utf-8")]
    prep = Preprocessor(stem=True, lemma=False)
    t0 = time.time()
    tokens = [prep.tokens(d["text"]) for d in docs]
    print(f"tokenized {len(docs)} docs in {time.time()-t0:.1f}s", flush=True)
    inv = InvertedIndex.build(tokens)
    inv.save(os.path.join(IDX, "inverted.pkl"))
    print(f"inverted: {len(inv.postings)} terms", flush=True)
    pos = PositionalIndex.build([prep.tokens(d["text"], keep_stopwords=True) for d in docs])
    pos.save(os.path.join(IDX, "positional.pkl"))
    print(f"positional: {len(pos.positions)} terms", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
