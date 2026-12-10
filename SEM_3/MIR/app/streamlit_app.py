"""Streamlit demo for the Financial & Legal Enterprise Search Engine."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from finlegal_ir.dense import DenseIndex, QUERY_PREFIX, rrf_fuse
from finlegal_ir.indexes import BM25, InvertedIndex, PositionalIndex, TFIDFIndex
from finlegal_ir.multimodal import ClipIndex, late_fuse
from finlegal_ir.preprocess import Preprocessor

PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")

st.set_page_config(page_title="Financial & Legal Search", layout="wide")


@st.cache_resource
def load_core():
    docs = [json.loads(line) for line in open(os.path.join(PROC, "docs.jsonl"), encoding="utf-8")]
    doc_ids = [d["doc_id"] for d in docs]
    inv = InvertedIndex.load(os.path.join(IDX, "inverted.pkl"))
    pos = PositionalIndex.load(os.path.join(IDX, "positional.pkl"))
    return docs, doc_ids, inv, pos, TFIDFIndex(inv), BM25(inv), Preprocessor(stem=True)


@st.cache_resource
def load_dense():
    return DenseIndex(
        np.load(os.path.join(IDX, "dense_emb.npy")),
        json.load(open(os.path.join(IDX, "dense_ids.json"), encoding="utf-8")),
    )


@st.cache_resource
def load_bge():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


@st.cache_resource
def load_clip():
    return ClipIndex(
        np.load(os.path.join(IDX, "clip_emb.npy")),
        json.load(open(os.path.join(IDX, "clip_ids.json"), encoding="utf-8")),
    )


@st.cache_resource
def load_cross_encoder():
    from finlegal_ir.rerank import CrossEncoderReranker

    return CrossEncoderReranker()


def snippet(text: str, query: str, width: int = 420) -> str:
    low = text.lower()
    for word in sorted(query.lower().split(), key=len, reverse=True):
        if len(word) < 3:
            continue
        at = low.find(word)
        if at >= 0:
            start = max(0, at - width // 3)
            return ("..." if start else "") + text[start : start + width].replace("\n", " ") + "..."
    return text[:width].replace("\n", " ") + ("..." if len(text) > width else "")


def search(model: str, query: str, k: int, domains: list[str], rerank: bool, alpha: float):
    docs, doc_ids, inv, pos, tfidf, bm25, prep = load_core()
    allowed = {i for i, d in enumerate(docs) if d["domain"] in domains} if domains else set(range(len(docs)))
    pool = max(k * 20, 200)

    if model == "Boolean":
        from finlegal_ir.boolean import BooleanRetriever

        try:
            idxs = [i for i in BooleanRetriever(inv, pos, prep).search(query) if i in allowed]
        except ValueError as exc:
            st.error(str(exc))
            return docs, []
        ranked = [(i, 0.0) for i in idxs[:k]]
    elif model == "TF-IDF":
        ranked = [(i, s) for i, s in tfidf.search(prep.tokens(query), pool) if i in allowed][:k]
    elif model == "BM25":
        ranked = [(i, s) for i, s in bm25.search(prep.tokens(query), pool) if i in allowed][:k]
    elif model == "Dense (cosine)":
        dense = load_dense()
        vec = load_bge().encode([QUERY_PREFIX + query], convert_to_numpy=True)[0]
        ranked = [(i, s) for i, s in dense.search(vec, pool, "cosine") if i in allowed][:k]
    elif model == "Hybrid (RRF)":
        dense = load_dense()
        vec = load_bge().encode([QUERY_PREFIX + query], convert_to_numpy=True)[0]
        sparse = [i for i, _ in bm25.search(prep.tokens(query), 200)]
        den = [i for i, _ in dense.search(vec, 200, "cosine")]
        fused = rrf_fuse([sparse, den], top_k=pool)
        ranked = [(i, s) for i, s in fused if i in allowed][:k]
    else:  # multimodal
        dense = load_dense()
        vec = load_bge().encode([QUERY_PREFIX + query], convert_to_numpy=True)[0]
        txt = dense.search(vec, 200, "cosine")
        clip = load_clip()
        cvec = ClipIndex.encode_text([query])[0]
        img = clip.search(cvec, 200)
        t = {doc_ids[i]: s for i, s in txt}
        im = {clip.doc_ids[i]: s for i, s in img}
        fused = late_fuse(t, im, alpha, top_k=pool)
        id_to_i = {d: i for i, d in enumerate(doc_ids)}
        ranked = [(id_to_i[d], s) for d, s in fused if id_to_i[d] in allowed][:k]

    if rerank and model != "Boolean" and ranked:
        texts = [docs[i]["text"] for i, _ in ranked[:50]]
        reranked = load_cross_encoder().rerank(query, [i for i, _ in ranked[:50]], texts, top_k=k)
        ranked = reranked
    return docs, ranked


st.title("Financial & Legal Enterprise Search")
st.caption("MMDocIR train corpus: annual reports, legal agreements, regulatory documents")

with st.sidebar:
    model = st.selectbox(
        "Retrieval model",
        ["BM25", "Dense (cosine)", "Hybrid (RRF)", "TF-IDF", "Multimodal (text+image)", "Boolean"],
    )
    domains = st.multiselect("Domains", ["TAT-DQA", "DUDE", "MP-DocVQA"], default=["TAT-DQA", "DUDE", "MP-DocVQA"])
    k = st.slider("Top-k", 1, 20, 10)
    rerank = st.checkbox("Cross-encoder rerank top-50", value=False)
    alpha = st.slider("Text weight (multimodal)", 0.0, 1.0, 0.80, 0.05)
    st.markdown("**Boolean syntax:** `AND`, `OR`, `NOT`, `( )`, `\"quoted phrase\"`")

examples = {
    "Revenue guidance": "quarterly revenue growth and operating margin guidance",
    "Indemnification": "indemnification obligations and breach of contract remedies",
    "Cash flows phrase": '"consolidated statements of cash flows"',
    "Net income charts": "Find documents showing year-over-year net income trends with supporting financial chart evidence.",
}
st.markdown("**Example queries**")
cols = st.columns(len(examples))
query = st.text_input("Query", value=examples["Revenue guidance"])
for col, (label, text) in zip(cols, examples.items()):
    if col.button(label, use_container_width=True):
        query = text

if query:
    with st.spinner("Retrieving..."):
        docs, ranked = search(model, query, k, domains, rerank, alpha)
    st.write(f"**{len(ranked)} results**")
    for rank, (i, score) in enumerate(ranked, 1):
        d = docs[i]
        with st.container(border=True):
            left, right = st.columns([1, 3])
            with left:
                img_path = os.path.join(ROOT, d.get("image_path") or "")
                if os.path.isfile(img_path):
                    st.image(img_path, use_container_width=True)
            with right:
                st.markdown(f"**{rank}. {d['file_name']} — page {d['page']}**")
                st.caption(f"{d['domain']} · score {score:.4f} · `{d['doc_id']}`")
                st.write(snippet(d["text"], query))
