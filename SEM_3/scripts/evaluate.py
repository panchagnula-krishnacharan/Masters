"""Evaluate sparse, dense, hybrid, reranked and multimodal retrieval.

Stages are independent and checkpointed so a long CPU job can be resumed:

    python scripts/evaluate.py --stages base
    python scripts/evaluate.py --stages rerank
    python scripts/evaluate.py --stages colbert
    python scripts/evaluate.py --stages multimodal
    python scripts/evaluate.py --stages custom
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from finlegal_ir.dense import DenseIndex, QUERY_PREFIX, rrf_fuse
from finlegal_ir.indexes import BM25, InvertedIndex, PositionalIndex, TFIDFIndex
from finlegal_ir.metrics import evaluate_run
from finlegal_ir.multimodal import ClipIndex, late_fuse
from finlegal_ir.preprocess import Preprocessor

PROC = os.path.join(ROOT, "data", "processed")
IDX = os.path.join(ROOT, "data", "indexes")
RES = os.path.join(ROOT, "report", "results")
DOMAINS = ["TAT-DQA", "DUDE", "MP-DocVQA"]
STAGES = ["base", "rerank", "colbert", "multimodal", "custom"]
METRICS = ["P@10", "Recall@10", "MAP", "MRR", "nDCG@10"]


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def save_json(path: str, payload) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def sample_split(queries: list[dict], n_test: int, n_dev: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(42)
    by_domain: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    for q in queries:
        by_domain[q["domain"]].append(q)
    test, dev = [], []
    for domain, rows in by_domain.items():
        rng.shuffle(rows)
        dev.extend(rows[:n_dev])
        test.extend(rows[n_dev : n_dev + n_test])
    return test, dev


class Context:
    def __init__(self, n_test: int, n_dev: int):
        os.makedirs(RES, exist_ok=True)
        self.docs = load_jsonl(os.path.join(PROC, "docs.jsonl"))
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.id_to_idx = {d: i for i, d in enumerate(self.doc_ids)}
        self.texts = [d["text"] for d in self.docs]
        queries = []
        for domain in DOMAINS:
            queries.extend(load_jsonl(os.path.join(PROC, f"queries_{domain}.jsonl")))
        self.test, self.dev = sample_split(queries, n_test, n_dev)
        self.inv = InvertedIndex.load(os.path.join(IDX, "inverted.pkl"))
        self.tfidf = TFIDFIndex(self.inv)
        self.bm25 = BM25(self.inv)
        self.prep = Preprocessor(stem=True)
        self.dense = DenseIndex(
            np.load(os.path.join(IDX, "dense_emb.npy")),
            json.load(open(os.path.join(IDX, "dense_ids.json"), encoding="utf-8")),
        )

    def bge(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def stage_base(ctx: Context) -> None:
    t0 = time.time()
    model = ctx.bge()
    q_emb = model.encode(
        [QUERY_PREFIX + q["query"] for q in ctx.test],
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    runs = {"bm25": {}, "tfidf": {}, "dense_cos": {}, "dense_dot": {}}
    for q, vec in zip(ctx.test, q_emb):
        qid = q["qid"]
        toks = ctx.prep.tokens(q["query"])
        runs["bm25"][qid] = [ctx.doc_ids[i] for i, _ in ctx.bm25.search(toks, 100)]
        runs["tfidf"][qid] = [ctx.doc_ids[i] for i, _ in ctx.tfidf.search(toks, 100)]
        runs["dense_cos"][qid] = [ctx.doc_ids[i] for i, _ in ctx.dense.search(vec, 100, "cosine")]
        runs["dense_dot"][qid] = [ctx.doc_ids[i] for i, _ in ctx.dense.search(vec, 100, "dot")]
    for q in ctx.test:
        qid = q["qid"]
        a = [ctx.id_to_idx[d] for d in runs["bm25"][qid]]
        b = [ctx.id_to_idx[d] for d in runs["dense_cos"][qid]]
        runs["hybrid_rrf"] = runs.get("hybrid_rrf", {})
        runs["hybrid_rrf"][qid] = [ctx.doc_ids[i] for i, _ in rrf_fuse([a, b], top_k=100)]
    print(f"base runs {time.time()-t0:.1f}s", flush=True)

    qrels = {q["qid"]: set(q["positives"]) for q in ctx.test}
    results = {name: evaluate_run(run, qrels, k=10) for name, run in runs.items()}
    for name, row in results.items():
        print(name, {k: round(v, 4) for k, v in row.items()}, flush=True)

    domain_results = {}
    for dom in DOMAINS:
        qids = {q["qid"] for q in ctx.test if q["domain"] == dom}
        dq = {qid: qrels[qid] for qid in qids}
        domain_results[dom] = {name: evaluate_run(run, dq) for name, run in runs.items()}

    from finlegal_ir.metrics import ndcg_at_k

    wins = []
    for q in ctx.test:
        b = ndcg_at_k(runs["bm25"][q["qid"]], qrels[q["qid"]], 10)
        d = ndcg_at_k(runs["dense_cos"][q["qid"]], qrels[q["qid"]], 10)
        if d > b:
            wins.append({"qid": q["qid"], "query": q["query"], "domain": q["domain"], "bm25": b, "dense": d})
    analysis = {
        "dense_beats_bm25": len(wins),
        "bm25_beats_dense": sum(
            1
            for q in ctx.test
            if ndcg_at_k(runs["bm25"][q["qid"]], qrels[q["qid"]], 10)
            > ndcg_at_k(runs["dense_cos"][q["qid"]], qrels[q["qid"]], 10)
        ),
        "examples": wins[:10],
    }
    save_json(os.path.join(RES, "runs.json"), runs)
    save_json(
        os.path.join(RES, "main_results.json"),
        {
            "test_size": len(ctx.test),
            "dev_size": len(ctx.dev),
            "results": results,
            "by_domain": domain_results,
            "analysis": analysis,
        },
    )
    save_json(
        os.path.join(RES, "split.json"),
        {"test": [q["qid"] for q in ctx.test], "dev": [q["qid"] for q in ctx.dev]},
    )


def resume_state(path: str) -> dict:
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return {"done": [], "before": {}, "after": {}}


def stage_rerank(ctx: Context, n_queries: int = 200, n_candidates: int = 30) -> None:
    runs = json.load(open(os.path.join(RES, "runs.json"), encoding="utf-8"))
    rng = random.Random(7)
    qs = rng.sample(ctx.test, min(n_queries, len(ctx.test)))
    partial_path = os.path.join(RES, "rerank_partial.json")
    state = resume_state(partial_path)
    done = set(state["done"])
    todo = [q for q in qs if q["qid"] not in done]
    print(f"rerank: {len(qs)} queries, {len(done)} done, {len(todo)} todo", flush=True)

    from finlegal_ir.rerank import CrossEncoderReranker

    ce = CrossEncoderReranker() if todo else None
    t0 = time.time()
    for n, q in enumerate(todo, 1):
        qid = q["qid"]
        cand_sets = {
            "bm25_ce": runs["bm25"][qid][:n_candidates],
            "dense_ce": runs["dense_cos"][qid][:n_candidates],
            "hybrid_ce": runs["hybrid_rrf"][qid][:n_candidates],
        }
        state["before"]["bm25"] = state["before"].get("bm25", {})
        state["before"]["dense_cos"] = state["before"].get("dense_cos", {})
        state["before"]["hybrid_rrf"] = state["before"].get("hybrid_rrf", {})
        state["before"]["bm25"][qid] = cand_sets["bm25_ce"]
        state["before"]["dense_cos"][qid] = cand_sets["dense_ce"]
        state["before"]["hybrid_rrf"][qid] = cand_sets["hybrid_ce"]
        for name, cand in cand_sets.items():
            idxs = [ctx.id_to_idx[d] for d in cand]
            state["after"][name] = state["after"].get(name, {})
            state["after"][name][qid] = [
                ctx.doc_ids[i] for i, _ in ce.rerank(q["query"], idxs, ctx.texts, top_k=10)
            ]
        state["done"].append(qid)
        if n % 20 == 0 or n == len(todo):
            save_json(partial_path, state)
            rate = n / max(time.time() - t0, 1e-9)
            print(f"  rerank {n}/{len(todo)} ({rate:.2f} q/s)", flush=True)

    qrels = {q["qid"]: set(q["positives"]) for q in qs}
    for run in state["after"].values():
        for qid, docs in list(run.items()):
            run[qid] = [ctx.doc_ids[i] if isinstance(i, int) else i for i in docs]
    results = {
        "before": {name: evaluate_run(run, qrels) for name, run in state["before"].items()},
        "after": {name: evaluate_run(run, qrels) for name, run in state["after"].items()},
        "n": len(qs),
    }
    save_json(os.path.join(RES, "rerank_results.json"), results)
    print("rerank before", {k: round(v["nDCG@10"], 4) for k, v in results["before"].items()})
    print("rerank after ", {k: round(v["nDCG@10"], 4) for k, v in results["after"].items()})


def stage_colbert(ctx: Context, n_queries: int = 60, n_candidates: int = 10) -> None:
    runs = json.load(open(os.path.join(RES, "runs.json"), encoding="utf-8"))
    rng = random.Random(11)
    qs = rng.sample(ctx.test, min(n_queries, len(ctx.test)))
    partial_path = os.path.join(RES, "colbert_partial.json")
    state = resume_state(partial_path)
    done = set(state["done"])
    todo = [q for q in qs if q["qid"] not in done]
    print(f"colbert: {len(qs)} queries, {len(done)} done, {len(todo)} todo", flush=True)

    from finlegal_ir.colbert import ColBERTReranker

    colbert = ColBERTReranker() if todo else None
    t0 = time.time()
    for n, q in enumerate(todo, 1):
        qid = q["qid"]
        cand = runs["dense_cos"][qid][:n_candidates]
        state["before"][qid] = cand
        idxs = [ctx.id_to_idx[d] for d in cand]
        scores = colbert.score(q["query"], [ctx.texts[i] for i in idxs])
        ranked = sorted(zip(idxs, scores), key=lambda x: -x[1])[:10]
        state["after"][qid] = [ctx.doc_ids[i] for i, _ in ranked]
        state["done"].append(qid)
        if n % 10 == 0 or n == len(todo):
            save_json(partial_path, state)
            print(f"  colbert {n}/{len(todo)} ({n/max(time.time()-t0,1e-9):.2f} q/s)", flush=True)

    qrels = {q["qid"]: set(q["positives"]) for q in qs}
    results = {
        "before": evaluate_run(state["before"], qrels),
        "after": evaluate_run(state["after"], qrels),
        "n": len(qs),
    }
    save_json(os.path.join(RES, "colbert_results.json"), results)
    print("colbert", {k: round(v["nDCG@10"], 4) for k, v in results.items() if k in ("before", "after")})


def stage_multimodal(ctx: Context, n_queries: int = 150) -> None:
    clip = ClipIndex(
        np.load(os.path.join(IDX, "clip_emb.npy")),
        json.load(open(os.path.join(IDX, "clip_ids.json"), encoding="utf-8")),
    )
    clip_set = set(clip.doc_ids)
    finance = [q for q in ctx.test if q["domain"] == "TAT-DQA" and any(p in clip_set for p in q["positives"])]
    finance = finance[:n_queries]
    finance_dev = [
        q for q in ctx.dev if q["domain"] == "TAT-DQA" and any(p in clip_set for p in q["positives"])
    ]
    all_qs = finance + finance_dev
    model = ctx.bge()
    text_emb = model.encode(
        [QUERY_PREFIX + q["query"] for q in all_qs], batch_size=64, convert_to_numpy=True
    )
    clip_emb = ClipIndex.encode_text([q["query"] for q in all_qs])
    text_vec = {q["qid"]: text_emb[i] for i, q in enumerate(all_qs)}
    image_vec = {q["qid"]: clip_emb[i] for i, q in enumerate(all_qs)}

    def mm_runs(qs, alpha):
        out = {"image": {}, "text": {}, "late": {}}
        for q in qs:
            qid = q["qid"]
            img = clip.search(image_vec[qid], top_k=100)
            txt = ctx.dense.search(text_vec[qid], top_k=100, mode="cosine")
            out["image"][qid] = [clip.doc_ids[i] for i, _ in img]
            out["text"][qid] = [ctx.doc_ids[i] for i, _ in txt]
            t = {ctx.doc_ids[i]: s for i, s in txt}
            im = {clip.doc_ids[i]: s for i, s in img}
            out["late"][qid] = [d for d, _ in late_fuse(t, im, alpha, top_k=100)]
        return out

    dev_qrels = {q["qid"]: set(q["positives"]) for q in finance_dev}
    best_alpha, best_score = 0.5, -1.0
    for alpha in (0.2, 0.35, 0.5, 0.65, 0.8):
        r = mm_runs(finance_dev, alpha)
        s = evaluate_run(r["late"], dev_qrels)["nDCG@10"]
        if s > best_score:
            best_alpha, best_score = alpha, s
    print(f"multimodal alpha={best_alpha} dev nDCG={best_score:.4f}", flush=True)
    mm = mm_runs(finance, best_alpha)
    mm_qrels = {q["qid"]: set(q["positives"]) for q in finance}
    results = {name: evaluate_run(run, mm_qrels) for name, run in mm.items()}
    save_json(
        os.path.join(RES, "multimodal_results.json"),
        {"alpha": best_alpha, "n": len(finance), "results": results},
    )
    print("multimodal", {k: round(v["nDCG@10"], 4) for k, v in results.items()}, flush=True)


def stage_custom(ctx: Context) -> None:
    custom_path = os.path.join(ROOT, "data", "queries", "custom_queries.jsonl")
    if not os.path.exists(custom_path):
        print("no custom queries", flush=True)
        return
    custom = load_jsonl(custom_path)
    model = ctx.bge()
    emb = model.encode([QUERY_PREFIX + q["query"] for q in custom], convert_to_numpy=True)
    runs = {"bm25": {}, "dense_cos": {}, "hybrid_rrf": {}}
    for q, vec in zip(custom, emb):
        qid = q["qid"]
        sparse = ctx.bm25.search(ctx.prep.tokens(q["query"]), 100)
        den = ctx.dense.search(vec, 100, "cosine")
        runs["bm25"][qid] = [ctx.doc_ids[i] for i, _ in sparse]
        runs["dense_cos"][qid] = [ctx.doc_ids[i] for i, _ in den]
        runs["hybrid_rrf"][qid] = [
            ctx.doc_ids[i] for i, _ in rrf_fuse([[i for i, _ in sparse], [i for i, _ in den]], top_k=100)
        ]
    from finlegal_ir.boolean import BooleanRetriever

    pos_idx = PositionalIndex.load(os.path.join(IDX, "positional.pkl"))
    boolean = BooleanRetriever(ctx.inv, pos_idx, ctx.prep)
    runs["boolean_phrase"] = {
        q["qid"]: [ctx.doc_ids[i] for i in boolean.search(q["query"])] for q in custom if '"' in q["query"]
    }
    qrels = {q["qid"]: set(q["positives"]) for q in custom}
    results = {name: evaluate_run(run, qrels) for name, run in runs.items()}
    results = {name: row for name, row in results.items() if row}
    save_json(os.path.join(RES, "custom_results.json"), {"n": len(custom), "results": results})
    print("custom", {k: round(v["nDCG@10"], 4) for k, v in results.items()}, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma-separated subset of {STAGES}")
    ap.add_argument("--n-test", type=int, default=400, help="per domain")
    ap.add_argument("--n-dev", type=int, default=100, help="per domain")
    ap.add_argument("--rerank-n", type=int, default=200)
    ap.add_argument("--colbert-n", type=int, default=60)
    ap.add_argument("--multimodal-n", type=int, default=150)
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages: {sorted(unknown)}")

    if "base" not in stages and not os.path.exists(os.path.join(RES, "runs.json")):
        raise SystemExit("base stage has not been run; run --stages base first")

    ctx = Context(args.n_test, args.n_dev)
    print(f"docs {len(ctx.docs)} | test {len(ctx.test)} dev {len(ctx.dev)}", flush=True)
    if "base" in stages:
        stage_base(ctx)
    if "rerank" in stages:
        stage_rerank(ctx, args.rerank_n)
    if "colbert" in stages:
        stage_colbert(ctx, args.colbert_n)
    if "multimodal" in stages:
        stage_multimodal(ctx, args.multimodal_n)
    if "custom" in stages:
        stage_custom(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
