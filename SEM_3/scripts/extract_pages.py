"""Extract page images + metadata from the three MMDocIR parquet shards.

Streams row batches so a 7 GB parquet never lands in RAM whole.
Resumable: rows whose image already exists are skipped.
"""
import json
import os
import re
import sys

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "mmdocir", "parquet")
OUT = os.path.join(ROOT, "data", "processed")
PAGES_DIR = os.path.join(OUT, "pages")
META = os.path.join(OUT, "pages.jsonl")

SHARDS = ["TAT-DQA_filter.parquet", "DUDE_filter.parquet", "MP-DocVQA_filter.parquet"]


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:120]


def load_done() -> set[str]:
    done = set()
    if os.path.exists(META):
        with open(META, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["doc_id"])
                except (KeyError, json.JSONDecodeError):
                    pass
    return done


def main() -> int:
    os.makedirs(PAGES_DIR, exist_ok=True)
    done = load_done()
    print(f"already extracted: {len(done)}", flush=True)
    with open(META, "a", encoding="utf-8") as meta:
        for shard in SHARDS:
            path = os.path.join(RAW, shard)
            if not os.path.exists(path):
                print(f"MISSING {path}", flush=True)
                continue
            pf = pq.ParquetFile(path)
            total = pf.metadata.num_rows
            print(f"==> {shard}: {total} rows", flush=True)
            for batch in tqdm(pf.iter_batches(batch_size=16), total=(total + 15) // 16):
                cols = batch.to_pydict()
                for i in range(batch.num_rows):
                    domain = cols["domain"][i]
                    fname = cols["file_name"][i]
                    page = int(cols["page"][i])
                    doc_id = f"{domain}:{fname}:{page}"
                    if doc_id in done:
                        continue
                    rel = os.path.join(safe(domain), safe(fname), f"p{page:04d}.jpg")
                    img_path = os.path.join(PAGES_DIR, rel)
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    img = Image.open(__import__("io").BytesIO(cols["image"][i]))
                    img = img.convert("RGB")
                    img.save(img_path, "JPEG", quality=90)
                    rec = {
                        "doc_id": doc_id,
                        "domain": domain,
                        "file_name": fname,
                        "page": page,
                        "width": img.width,
                        "height": img.height,
                        "page_size": cols["page_size"][i],
                        "layouts": cols["layouts"][i],
                        "image_path": os.path.relpath(img_path, ROOT).replace("\\", "/"),
                    }
                    meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add(doc_id)
                meta.flush()
    print(f"extracted total: {len(done)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
