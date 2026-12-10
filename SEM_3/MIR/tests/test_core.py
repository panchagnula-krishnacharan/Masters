import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from finlegal_ir.boolean import BooleanRetriever
from finlegal_ir.indexes import BM25, InvertedIndex, PositionalIndex, TFIDFIndex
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
    assert Preprocessor(stem=False, keep_negations=False).tokens("not liable") == ["liable"]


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
    assert b.search("revenue OR cash AND flows") == [0, 2]
    assert b.search("(revenue OR cash) AND flows") == [0]
    assert b.search(" ") == []


def test_phrase_keeps_word_order_and_stopword_positions():
    p = Preprocessor()
    texts = [
        "Consolidated statements of cash flows",
        "Consolidated statements and cash flows",
        "Cash flows from consolidated statements of operations",
    ]
    inv = InvertedIndex.build([p.tokens(t) for t in texts])
    pos = PositionalIndex.build([p.tokens(t, keep_stopwords=True) for t in texts])
    assert BooleanRetriever(inv, pos, p).search('"consolidated statements of cash flows"') == [0]


@pytest.mark.parametrize("query", ["AND cash", "cash AND", "cash OR )", '"cash flows'])
def test_boolean_rejects_invalid_syntax(query):
    p = Preprocessor(stem=False)
    docs = [["cash", "flows"]]
    b = BooleanRetriever(InvertedIndex.build(docs), PositionalIndex.build(docs), p)
    with pytest.raises(ValueError):
        b.search(query)


def test_boolean_hyphenated_term_starting_with_operator():
    p = Preprocessor(stem=False)
    docs = [["not-for-profit"], ["profit"]]
    b = BooleanRetriever(InvertedIndex.build(docs), PositionalIndex.build(docs), p)
    assert b.search("not-for-profit") == [0]


def test_tfidf_cosine_ranks_exact_vector_first():
    docs = [["cash", "flow"], ["cash", "flow", "revenue"], ["breach"]]
    model = TFIDFIndex(InvertedIndex.build(docs))
    hits = model.search(["cash", "flow"])
    assert [doc for doc, _ in hits] == [0, 1]
    assert hits[0][1] == pytest.approx(1.0)
    assert model.search(["unseen"]) == []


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
