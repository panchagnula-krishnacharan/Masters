"""Auxiliary qrels for the assignment's own example queries (programmatic)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "queries", "custom_queries.jsonl")

QUERIES = [
    ("revenue_guidance", "quarterly revenue growth and operating margin guidance"),
    ("indemnification", "indemnification obligations and breach of contract remedies"),
    ("cash_flows_phrase", '"consolidated statements of cash flows"'),
    (
        "net_income_charts",
        "Find documents showing year-over-year net income trends with supporting financial chart evidence.",
    ),
]


def main() -> int:
    docs = [json.loads(line) for line in open(os.path.join(PROC, "docs.jsonl"), encoding="utf-8")]
    out = []
    for qid, query in QUERIES:
        if qid == "cash_flows_phrase":
            hits = [d["doc_id"] for d in docs if "consolidated statements of cash flows" in d["text"].lower()]
        elif qid == "indemnification":
            hits = [
                d["doc_id"]
                for d in docs
                if "indemnif" in d["text"].lower()
                and ("breach" in d["text"].lower() or "remed" in d["text"].lower())
            ]
        elif qid == "revenue_guidance":
            hits = [
                d["doc_id"]
                for d in docs
                if "revenue" in d["text"].lower()
                and ("operating margin" in d["text"].lower() or "margin guidance" in d["text"].lower())
            ]
        else:
            hits = [
                d["doc_id"]
                for d in docs
                if d["domain"] == "TAT-DQA"
                and "net income" in d["text"].lower()
                and any(l.get("type", "").lower() in {"table", "image"} for l in d["layouts"])
            ]
        out.append({"qid": qid, "query": query, "positives": hits})
        print(qid, len(hits))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
