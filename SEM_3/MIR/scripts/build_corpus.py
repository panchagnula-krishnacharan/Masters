"""Merge page metadata + OCR into docs.jsonl and build query/qrels files."""
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RAW = os.path.join(ROOT, "data", "raw", "mmdocir")

DOMAINS = ["TAT-DQA", "DUDE", "MP-DocVQA"]


def norm_domain(domain: str) -> str:
    return "DUDE" if domain.startswith("DUDE") else domain


def norm_id(doc_id: str) -> str:
    return "DUDE:" + doc_id[len("DUDE_long:") :] if doc_id.startswith("DUDE_long:") else doc_id


def clean(text: str) -> str:
    text = text.replace("\x0c", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    pages = [json.loads(line) for line in open(os.path.join(PROC, "pages.jsonl"), encoding="utf-8")]
    ocr_path = os.path.join(PROC, "ocr.jsonl")
    ocr = {}
    if os.path.exists(ocr_path):
        for line in open(ocr_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ocr[rec["doc_id"]] = clean(rec["text"])
    print(f"pages {len(pages)}, ocr {len(ocr)}")

    with open(os.path.join(PROC, "docs.jsonl"), "w", encoding="utf-8") as out:
        for p in pages:
            text = ocr.get(p["doc_id"], "")
            domain = norm_domain(p["domain"])
            out.write(json.dumps({
                "doc_id": norm_id(p["doc_id"]),
                "domain": domain,
                "file_name": p["file_name"],
                "page": p["page"],
                "text": text,
                "image_path": p["image_path"],
                "layouts": p["layouts"],
            }, ensure_ascii=False) + "\n")

    by_domain = collections.Counter(p["domain"] for p in pages)
    empty = sum(1 for p in pages if not ocr.get(p["doc_id"]))
    print("docs per domain:", dict(by_domain), "empty text:", empty)

    all_ids = {norm_id(p["doc_id"]) for p in pages}
    for domain in DOMAINS:
        ann = os.path.join(RAW, "annotations_top1_negative", f"{domain}_train.jsonl")
        if not os.path.exists(ann):
            print(f"missing annotations: {ann}")
            continue
        from datasets import load_dataset

        rows = load_dataset("json", data_files=ann, split="train")
        out_q = os.path.join(PROC, f"queries_{domain}.jsonl")
        kept = missing = 0
        with open(out_q, "w", encoding="utf-8") as out:
            for r in rows:
                pos = [f"{domain}:{p['doc_name']}:{int(p['page_id'])}" for p in r.get("positive_passages", [])]
                pos = [d for d in pos if d in all_ids]
                if not pos:
                    missing += 1
                    continue
                neg = [f"{domain}:{p['doc_name']}:{int(p['page_id'])}" for p in r.get("negative_passages", [])]
                out.write(json.dumps({
                    "qid": f"{domain}:{r['query_id']}",
                    "query": r["query"],
                    "domain": domain,
                    "positives": pos,
                    "negatives": [d for d in neg if d in all_ids],
                }, ensure_ascii=False) + "\n")
                kept += 1
        print(f"{domain}: queries kept {kept}, no-matching-positive {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
