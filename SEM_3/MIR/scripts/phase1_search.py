"""Run the classical retrieval methods on the MMDocIR page corpus or demo."""

import argparse
from pathlib import Path

from build_text_indexes import PROC, ROOT, build_indexes, load_documents
from finlegal_ir.boolean import BooleanRetriever
from finlegal_ir.indexes import BM25, TFIDFIndex
from finlegal_ir.preprocess import Preprocessor

DEMO_CORPUS = Path(ROOT) / "tests" / "fixtures" / "phase1_pages.jsonl"
RANKED_QUERIES = (
    "subscription sales expansion and gross margin outlook",
    "supplier indemnity and termination remedies after material breach",
)
BOOLEAN_QUERIES = (
    "(indemnity OR indemnification) AND breach AND NOT employment",
    '"consolidated statements of cash flows"',
)


def print_results(method: str, query: str, hits: list[tuple[int, float | None]], docs: list[dict]) -> None:
    print(f"\n{method} | {query}")
    if not hits:
        print("  No matches.")
    for rank, (doc_index, score) in enumerate(hits, start=1):
        doc = docs[doc_index]
        score_label = f"  score={score:.4f}" if score is not None else ""
        excerpt = " ".join(doc["text"].split())
        if len(excerpt) > 160:
            excerpt = excerpt[:157] + "..."
        print(f"  {rank}. {doc['doc_id']}{score_label}\n     {excerpt}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--demo", action="store_true", help="use the bundled synthetic pages")
    corpus.add_argument("--docs", type=Path, default=Path(PROC) / "docs.jsonl")
    parser.add_argument("--method", choices=("compare", "tfidf", "bm25", "boolean"), default="compare")
    parser.add_argument("--query", help="run one query instead of the assignment examples")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    path = DEMO_CORPUS if args.demo else args.docs
    if not path.is_file():
        parser.error(f"corpus file missing: {path}. See README.md for setup, or use --demo.")
    try:
        docs = load_documents(path)
        prep = Preprocessor()
        inverted, positional = build_indexes(docs, prep)
    except (ValueError, KeyError, TypeError, LookupError) as exc:
        parser.error(str(exc))
    if not positional.positions:
        parser.error(f"no searchable page text in {path}; check the OCR output")

    print("Corpus: synthetic demo pages" if args.demo else f"Corpus: {path}")
    print(
        f"{len(docs)} pages | {len(inverted.postings)} inverted terms | "
        f"{len(positional.positions)} positional terms"
    )
    blank = sum(not doc["text"].strip() for doc in docs)
    if blank:
        print(f"Pages with empty text: {blank}")

    if args.method in ("compare", "tfidf", "bm25"):
        rankers = {}
        if args.method in ("compare", "tfidf"):
            rankers["TF-IDF"] = TFIDFIndex(inverted)
        if args.method in ("compare", "bm25"):
            rankers["BM25"] = BM25(inverted)
        for query in RANKED_QUERIES if args.query is None else (args.query,):
            for name, ranker in rankers.items():
                hits = ranker.search(prep.query_tokens(query), args.top_k)
                print_results(name, query, hits, docs)

    if args.method == "boolean" or (args.query is None and args.method == "compare"):
        boolean = BooleanRetriever(inverted, positional, prep)
        for query in BOOLEAN_QUERIES if args.query is None else (args.query,):
            try:
                hits = boolean.search(query)
            except ValueError as exc:
                parser.error(str(exc))
            print_results("Boolean", query, [(doc, None) for doc in hits[:args.top_k]], docs)


if __name__ == "__main__":
    main()
