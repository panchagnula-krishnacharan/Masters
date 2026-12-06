"""OCR extracted pages with Windows.Media.Ocr. Resumable, append-only."""
import argparse
import json
import os
import sys
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, "data", "processed", "pages.jsonl")
OCR = os.path.join(ROOT, "data", "processed", "ocr.jsonl")

try:
    import winocr
except ImportError:
    winocr = None


def load_done() -> set[str]:
    done = set()
    if os.path.exists(OCR):
        with open(OCR, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["doc_id"])
                except (KeyError, json.JSONDecodeError):
                    pass
    return done


def work(rec: dict) -> tuple[str, str]:
    try:
        img = Image.open(os.path.join(ROOT, rec["image_path"]))
        res = winocr.recognize_pil_sync(img, "en-US")
        return rec["doc_id"], res.get("text", "") or ""
    except Exception as exc:  # keep going; rerun retries failed pages
        print(f"FAIL {rec['doc_id']}: {exc}", flush=True)
        return rec["doc_id"], ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if winocr is None:
        print("winocr not installed", flush=True)
        return 1
    if not os.path.exists(META):
        print(f"missing {META}; run extract_pages.py first", flush=True)
        return 1
    rows = []
    with open(META, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # extraction may be appending
    done = load_done()
    todo = [r for r in rows if r["doc_id"] not in done]
    print(f"pages {len(rows)}, done {len(done)}, todo {len(todo)}", flush=True)
    if not todo:
        return 0
    with open(OCR, "a", encoding="utf-8") as out, Pool(args.workers) as pool:
        for doc_id, text in tqdm(pool.imap_unordered(work, todo, chunksize=8), total=len(todo)):
            out.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
