"""Encode visually rich TAT-DQA page renders with CLIP (checkpointed)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.multimodal import CLIP_NAME, ClipIndex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")
PART = os.path.join(IDX, "clip_partial.npz")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="TAT-DQA")
    ap.add_argument("--layouts", default="table,image")
    args = ap.parse_args()
    wanted = set(args.domains.split(","))
    layouts = {x.strip().lower() for x in args.layouts.split(",") if x.strip()}
    docs = []
    with open(os.path.join(PROC, "docs.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["domain"] not in wanted:
                continue
            if layouts and not any(l.get("type", "").lower() in layouts for l in rec["layouts"]):
                continue
            docs.append(rec)
    print(f"encoding {len(docs)} pages", flush=True)

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(8)
    model = CLIPModel.from_pretrained(CLIP_NAME).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)
    cache = {}
    if os.path.exists(PART):
        z = np.load(PART, allow_pickle=True)
        cache = {doc_id: z["emb"][i] for i, doc_id in enumerate(z["ids"])}
    missing = [d for d in docs if d["doc_id"] not in cache]
    print(f"cached {len(cache)}, encode {len(missing)}", flush=True)
    for start in range(0, len(missing), 128):
        chunk = missing[start : start + 128]
        imgs = []
        for d in chunk:
            im = Image.open(os.path.join(ROOT, d["image_path"]))
            im.draft("RGB", (448, 448))  # decode JPEG at reduced size
            imgs.append(im.convert("RGB"))
        with torch.no_grad():
            inputs = proc(images=imgs, return_tensors="pt")
            feats = model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats.numpy()
        for d, vec in zip(chunk, feats):
            cache[d["doc_id"]] = vec
        np.savez_compressed(PART, ids=np.array(list(cache)), emb=np.stack(list(cache.values())))
        print(f"  {min(start+128, len(missing))}/{len(missing)}", flush=True)
    emb = np.stack([cache[d["doc_id"]] for d in docs])
    np.save(os.path.join(IDX, "clip_emb.npy"), emb)
    with open(os.path.join(IDX, "clip_ids.json"), "w", encoding="utf-8") as f:
        json.dump([d["doc_id"] for d in docs], f)
    print(f"clip: {emb.shape}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
