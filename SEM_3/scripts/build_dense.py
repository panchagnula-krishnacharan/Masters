"""Encode page text with BGE-small, checkpointing every chunk (incremental)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.dense import DenseIndex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")
PART = os.path.join(IDX, "dense_partial.npz")


def main() -> int:
    docs = [json.loads(line) for line in open(os.path.join(PROC, "docs.jsonl"), encoding="utf-8")]
    ids = [d["doc_id"] for d in docs]
    cache = {}
    if os.path.exists(PART):
        z = np.load(PART, allow_pickle=True)
        cache = {doc_id: z["emb"][i] for i, doc_id in enumerate(z["ids"])}
    missing = [d for d in docs if d["doc_id"] not in cache]
    print(f"docs {len(docs)}, cached {len(cache)}, encode {len(missing)}", flush=True)
    for start in range(0, len(missing), 512):
        chunk = missing[start : start + 512]
        emb = DenseIndex.encode(
            [f"{d['file_name']} page {d['page']}\n{d['text']}" for d in chunk], batch_size=32
        )
        for d, vec in zip(chunk, emb):
            cache[d["doc_id"]] = vec
        np.savez_compressed(PART, ids=np.array(list(cache)), emb=np.stack(list(cache.values())))
        print(f"  {min(start+512, len(missing))}/{len(missing)}", flush=True)
    emb = np.stack([cache[doc_id] for doc_id in ids])
    np.save(os.path.join(IDX, "dense_emb.npy"), emb)
    with open(os.path.join(IDX, "dense_ids.json"), "w", encoding="utf-8") as f:
        json.dump(ids, f)
    print(f"dense: {emb.shape}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
