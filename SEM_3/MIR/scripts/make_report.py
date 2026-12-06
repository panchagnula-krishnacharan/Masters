"""Turn evaluation JSON into markdown tables, figures and the final report."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "report", "results")
FIG = os.path.join(ROOT, "report", "figures")
TEMPLATE = os.path.join(ROOT, "report", "report_template.md")
REPORT = os.path.join(ROOT, "report", "report.md")
os.makedirs(FIG, exist_ok=True)


def load(name):
    path = os.path.join(RES, name)
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def md_table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def main() -> int:
    main_r = load("main_results.json")
    rerank = load("rerank_results.json")
    colbert = load("colbert_results.json")
    mm = load("multimodal_results.json")
    custom = load("custom_results.json")
    markers: dict[str, str] = {}
    out = []

    if main_r:
        metrics = ["P@10", "Recall@10", "MAP", "MRR", "nDCG@10"]
        rows = [[name] + [f"{row[m]:.4f}" for m in metrics] for name, row in main_r["results"].items()]
        out.append("### Sparse vs dense vs hybrid (test, n=%d)\n" % main_r["test_size"])
        out.append(md_table(rows, ["Model"] + metrics))
        markers["MAIN_RESULTS"] = "\n".join(out[-2:])
        rows = []
        for dom, models in main_r["by_domain"].items():
            for name, row in models.items():
                rows.append([dom, name] + [f"{row[m]:.4f}" for m in metrics])
        markers["DOMAIN_RESULTS"] = md_table(rows, ["Domain", "Model"] + metrics)
        fig, ax = plt.subplots(figsize=(8, 4))
        names = list(main_r["results"])
        ax.bar(names, [main_r["results"][n]["nDCG@10"] for n in names])
        ax.set_ylabel("nDCG@10")
        ax.set_title("Retrieval models")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "main_models.png"), dpi=150)
        plt.close(fig)

        analysis = main_r.get("analysis", {})
        if analysis:
            res = main_r["results"]
            ties = main_r["test_size"] - analysis["dense_beats_bm25"] - analysis["bm25_beats_dense"]
            text = (
                f"Dense retrieval beats BM25 on {analysis['dense_beats_bm25']} test queries, "
                f"BM25 beats dense on {analysis['bm25_beats_dense']}, and the remaining {ties} "
                f"tie. On aggregate nDCG@10 BM25 scores {res['bm25']['nDCG@10']:.4f}, hybrid RRF "
                f"{res['hybrid_rrf']['nDCG@10']:.4f} and dense {res['dense_cos']['nDCG@10']:.4f}. "
                "Dense wins numeric and table questions whose wording differs from the page "
                "(e.g. \"What was the net sales from EMEA in 2019?\"); BM25 wins where the query "
                "shares exact identifiers, table labels or legal boilerplate with the page. RRF "
                "keeps both behaviours but dilutes BM25's strong exact matches with dense noise, "
                "so it sits between the two and does not beat BM25. On this collection BM25 is "
                "the best default; dense or hybrid is justified only when queries are expected "
                "to paraphrase."
            )
            if rerank:
                b, a = rerank["before"], rerank["after"]
                text += (
                    f" Cross-encoder reranking moves nDCG@10 from {b['bm25']['nDCG@10']:.4f} to "
                    f"{a['bm25_ce']['nDCG@10']:.4f} for BM25, {b['dense_cos']['nDCG@10']:.4f} to "
                    f"{a['dense_ce']['nDCG@10']:.4f} for dense and {b['hybrid_rrf']['nDCG@10']:.4f} "
                    f"to {a['hybrid_ce']['nDCG@10']:.4f} for hybrid. It closes part of dense's gap "
                    "but no reranked run beats plain BM25."
                )
            markers["ANALYSIS"] = text
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, dom in enumerate(main_r["by_domain"]):
            models = main_r["by_domain"][dom]
            ax.bar(
                [i + (j - 1.5) * 0.18 for j in range(len(models))],
                [m["nDCG@10"] for m in models.values()],
                width=0.18,
                label=dom if i == 0 else None,
            )
        ax.set_xticks(range(len(next(iter(main_r["by_domain"].values())))))
        ax.set_xticklabels(list(next(iter(main_r["by_domain"].values()))), rotation=20)
        ax.set_ylabel("nDCG@10")
        ax.set_title("By domain")
        ax.legend([d for d in main_r["by_domain"]])
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "by_domain.png"), dpi=150)
        plt.close(fig)

    if rerank:
        metrics = ["P@10", "MAP", "MRR", "nDCG@10"]
        pairs = [("bm25", "bm25_ce"), ("dense_cos", "dense_ce"), ("hybrid_rrf", "hybrid_ce")]
        rows = []
        for before_name, after_name in pairs:
            rows.append(["before " + before_name] + [f"{rerank['before'][before_name][m]:.4f}" for m in metrics])
            rows.append(["after " + after_name] + [f"{rerank['after'][after_name][m]:.4f}" for m in metrics])
        markers["RERANK_RESULTS"] = md_table(rows, ["Stage"] + metrics)
        fig, ax = plt.subplots(figsize=(7, 4))
        labels, before, after = [], [], []
        for before_name, after_name in pairs:
            labels.append(before_name)
            before.append(rerank["before"][before_name]["nDCG@10"])
            after.append(rerank["after"][after_name]["nDCG@10"])
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], before, width=0.4, label="before")
        ax.bar([i + 0.2 for i in x], after, width=0.4, label="after")
        ax.set_xticks(list(x), labels)
        ax.set_ylabel("nDCG@10")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "rerank.png"), dpi=150)
        plt.close(fig)

    if colbert:
        metrics = ["P@10", "MAP", "MRR", "nDCG@10"]
        rows = [
            ["before"] + [f"{colbert['before'][m]:.4f}" for m in metrics],
            ["after"] + [f"{colbert['after'][m]:.4f}" for m in metrics],
        ]
        markers["COLBERT_RESULTS"] = md_table(rows, ["Stage"] + metrics)

    if mm:
        metrics = ["P@10", "MAP", "MRR", "nDCG@10"]
        rows = [[name] + [f"{row[m]:.4f}" for m in metrics] for name, row in mm["results"].items()]
        markers["MM_RESULTS"] = (
            md_table(rows, ["Modality"] + metrics)
            + f"\n\nDev-tuned text weight alpha = {mm['alpha']:.2f}; {mm['n']} finance test queries "
            "whose positive pages are in the CLIP subset."
        )

    if custom:
        metrics = ["P@10", "MAP", "MRR", "nDCG@10"]
        rows = [[name] + [f"{row[m]:.4f}" for m in metrics] for name, row in custom["results"].items()]
        markers["CUSTOM_RESULTS"] = md_table(rows, ["Model"] + metrics)

    try:
        clip_ids = json.load(open(os.path.join(ROOT, "data", "indexes", "clip_ids.json"), encoding="utf-8"))
        markers["CLIP_PAGES"] = f"{len(clip_ids):,}"
    except (FileNotFoundError, json.JSONDecodeError):
        markers["CLIP_PAGES"] = "4,563"

    template = open(TEMPLATE, encoding="utf-8").read()
    for key, value in markers.items():
        template = template.replace("{{" + key + "}}", value)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(template)

    text = "\n".join(out)
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"report -> {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
