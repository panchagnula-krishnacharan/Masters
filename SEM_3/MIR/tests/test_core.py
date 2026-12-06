import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.boolean import BooleanRetriever
from finlegal_ir.indexes import BM25, InvertedIndex, PositionalIndex
from finlegal_ir.metrics import evaluate_run, ndcg_at_k, precision_at_k, reciprocal_rank
from finlegal_ir.preprocess import Preprocessor


def test_tokenizer_keeps_numbers_and_hyphens():
    p = Preprocessor(stem=False)
    assert p.tokens("Q1 2023 revenue was $1.5 billion, year-over-year.") == [
        "q1", "2023", "revenue", "1.5", "billion", "year-over-year",
    ]


def test_stemming_matches_inflections():
    p = Preprocessor(stem=True)
    assert p.tokens("obligations") == p.tokens("obligation")


def test_stopwords_removed_but_negations_kept():
    p = Preprocessor(stem=False)
    assert "the" not in p.tokens("the contract")
    assert "not" in p.tokens("not liable")


def test_boolean_and_phrase():
    docs = [["cash", "flows", "from", "operations"], ["cash", "flow", "only"], ["revenue", "growth"]]
    inv = InvertedIndex.build(docs)
    pos = PositionalIndex.build(docs)
    p = Preprocessor(stem=False)
    b = BooleanRetriever(inv, pos, p)
    assert b.search("cash AND flows") == [0]
    assert b.search('"cash flows"') == [0]
    assert b.search("cash AND NOT flows") == [1]
    assert b.search("revenue OR cash") == [0, 1, 2]


def test_bm25_ranks_more_relevant_doc_first():
    docs = [
        ["revenue", "growth", "revenue", "margin"],
        ["revenue", "only"],
        ["unrelated", "text"],
    ]
    bm = BM25(InvertedIndex.build(docs))
    ranked = [d for d, _ in bm.search(["revenue", "growth"], top_k=2)]
    assert ranked[0] == 0


def test_metrics_known_values():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d"}
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert reciprocal_rank(ranked, rel) == 0.5
    assert math.isclose(ndcg_at_k(ranked, rel, 4), (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    out = evaluate_run({"q": ranked}, {"q": rel}, k=2)
    assert set(out) == {"P@2", "Recall@2", "MAP", "MRR", "nDCG@2"}
