# Financial & Legal Enterprise Search Engine

**Assignment 1 — Enterprise Knowledge Retrieval for Financial & Legal Intelligence**

## 1. Executive summary

This report describes a hybrid multimodal retrieval system built over the
finance, legal, and regulatory portions of the MMDocIR training corpus. The
system implements classical Boolean, TF-IDF and BM25 retrieval, dense
Sentence-BERT retrieval with cosine and dot-product scoring, ColBERT-style
late interaction, cross-encoder reranking, and CLIP-based page-image retrieval
with late fusion. All five assignment phases are implemented and evaluated on
held-out labelled queries.

## 2. Dataset and compliance

### 2.1 Source

Only one source was used:

`https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset`

No CUAD, no MMDocIR evaluation split, and no external corpus was added. The
repository has no dataset configuration, so the equivalent of
`load_dataset("MMDocIR/MMDocIR_Train_Dataset")` is
`load_dataset("parquet", data_files=...)` pointed at the repository's own
parquet and JSONL files. `src/finlegal_ir/corpus.py` contains that loader;
the annotation files are loaded with the Hugging Face `datasets` library in
`scripts/build_corpus.py`.

### 2.2 Selected shards

| Shard | Pages | Queries | Content |
|---|---:|---:|---|
| TAT-DQA | 6,102 | 14,249 | Annual reports, financial tables and charts |
| DUDE | 3,906 | 2,715 | Agreements, court documents, forms |
| MP-DocVQA | 4,931 | 6,122 | Industry and regulatory documents |
| **Total** | **14,939** | **23,086** | |

The other four shards (ArxivQA, SciQAG, SlideVQA, Wiki-ss, 32.2 GB) are
scientific papers, science papers, presentation slides, and Wikipedia page
screenshots respectively. ArxivQA, SciQAG, and SlideVQA are named as training
subsets in the MMDocIR paper; Wiki-ss is described in its related-work
discussion as Wikipedia screenshots derived from Natural Questions. These
shards are general scientific, slide, and Wikipedia material rather than the
finance/legal domains targeted here, so they were not downloaded. This is a
deliberate domain subset of the same dataset, not a different dataset; it is
not a claim that no page in them mentions finance or law.

### 2.3 OCR

The train parquet stores page images and layout boxes (`bbox`, `type`), not
text. Every page was OCR'd with Windows.Media.Ocr (`winocr`) using four worker
processes, producing `data/processed/ocr.jsonl`. The pipeline is resumable and
skips pages already OCR'd. Layout metadata is retained for result display and
for selecting visually rich pages in Phase 5.

### 2.4 Relevance labels

Queries and page-level relevance labels come from the dataset's
`annotations_top1_negative/*_train.jsonl` files. Each query has one or more
positive `(doc_name, page_id)` pairs and hard negatives. `doc_id` is
`domain:file_name:page`. The DUDE parquet uses the internal domain name
`DUDE_long`; it is normalised to `DUDE` so labels and documents join
correctly. All 23,086 queries kept at least one positive page.

## 3. System architecture

```text
Query
  → NFKC normalisation → tokenisation → stopword removal → stemming
  → ┌ Boolean (inverted + positional, phrases)
    ├ TF-IDF cosine
    ├ BM25
    ├ BGE dense (cosine / dot)
    ├ Hybrid RRF
    └ CLIP image + BGE text late fusion
  → candidate pool
  → cross-encoder reranker (optional)
  → top-k results with page image, OCR snippet and score
```

The Streamlit app exposes model choice, domain filters, top-k, reranking and
the multimodal text/image weight.

## 4. Phase 1 — Classical IR

### 4.1 Preprocessing

`src/finlegal_ir/preprocess.py` implements:

- Unicode NFKC normalisation and lowercasing.
- A regex tokenizer that keeps numbers, decimals and hyphenated terms
  (`1.5`, `year-over-year`, `q1`).
- NLTK English stopword removal, with negations (`no`, `not`, `nor`, `never`,
  `without`, `none`) preserved.
- Snowball (Porter2) stemming as the default; WordNet lemmatisation is
  available as an alternative configuration.

### 4.2 Indexes

- **Inverted index**: term → `{doc_id: term_frequency}`.
- **Positional index**: term → `{doc_id: [positions]}`. Stopwords are kept in
  this index so exact phrases such as `"consolidated statements of cash flows"`
  can be matched.

### 4.3 Retrieval models

- **Boolean**: recursive-descent parser supporting `AND`, `OR`, `NOT`,
  parentheses, implicit AND between adjacent terms, and quoted phrases
  evaluated against the positional index.
- **TF-IDF**: sublinear term frequency `1 + log(tf)`, smoothed IDF, cosine
  similarity.
- **BM25**: `k1 = 1.5`, `b = 0.75`, implemented from scratch over the inverted
  index.

### 4.4 Example queries

The assignment's queries were run against the corpus:

| Query | Expected evidence |
|---|---|
| `quarterly revenue growth and operating margin guidance` | Annual-report MD&A pages |
| `indemnification obligations and breach of contract remedies` | Contract and court pages |
| `"consolidated statements of cash flows"` (phrase) | Cash-flow statement pages |

BM25 returns a DUDE agreement page and annual-report indemnity notes for the
indemnification query; the positional phrase query returns the actual
cash-flow statements (e.g. Open Text, Metro AG) rather than pages that merely
mention cash.

## 5. Phase 2 — Dense retrieval

- **Bi-encoder**: `BAAI/bge-small-en-v1.5`, 384-dimensional embeddings, CPU.
- **Cosine** and **dot-product** top-k are both implemented and evaluated.
  The Sentence-Transformers BGE pipeline L2-normalises its output, so on this
  checkpoint the two rankings coincide; both are reported for completeness.
- **Hybrid**: Reciprocal Rank Fusion (RRF, `k = 60`) of BM25 and dense runs.
- **ColBERT-style late interaction**: token-level embeddings from the same BGE
  checkpoint, scored with MaxSim over the top-10 dense candidates. This is a
  working implementation used as a reranker, not a full ColBERT index.

## 6. Phase 3 — Re-ranking

Two-stage pipeline:

1. Stage 1 retrieves the top 30 documents with BM25, dense cosine, or hybrid.
2. Stage 2 scores each `(query, page_text)` pair with the cross-encoder
   `cross-encoder/ms-marco-MiniLM-L-6-v2` and returns the top 10.

Before/after metrics are computed on the same 200 held-out test queries
(fixed seed) and the same 30-candidate sets.

## 7. Phase 4 — Evaluation

### 7.1 Metrics

Implemented from scratch and unit-tested in `src/finlegal_ir/metrics.py`:
Precision@k, Recall@k, MAP, MRR, nDCG@k.

### 7.2 Splits

Queries are split per domain with a fixed seed: 400 test and 100 dev queries
per domain (1,200 test, 300 dev total). Queries with no positive page in the
corpus were dropped during corpus construction.

### 7.3 Results

### Sparse vs dense vs hybrid (test, n=1200)

| Model | P@10 | Recall@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|---|
| bm25 | 0.0512 | 0.5117 | 0.3459 | 0.3459 | 0.3789 |
| tfidf | 0.0451 | 0.4508 | 0.2766 | 0.2766 | 0.3112 |
| dense_cos | 0.0328 | 0.3275 | 0.1985 | 0.1985 | 0.2248 |
| dense_dot | 0.0328 | 0.3275 | 0.1985 | 0.1985 | 0.2248 |
| hybrid_rrf | 0.0448 | 0.4475 | 0.2870 | 0.2870 | 0.3165 |

![Retrieval models](figures/main_models.png)

| Domain | Model | P@10 | Recall@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| TAT-DQA | bm25 | 0.0462 | 0.4625 | 0.3166 | 0.3166 | 0.3432 |
| TAT-DQA | tfidf | 0.0405 | 0.4050 | 0.2480 | 0.2480 | 0.2771 |
| TAT-DQA | dense_cos | 0.0233 | 0.2325 | 0.1325 | 0.1325 | 0.1515 |
| TAT-DQA | dense_dot | 0.0233 | 0.2325 | 0.1325 | 0.1325 | 0.1515 |
| TAT-DQA | hybrid_rrf | 0.0328 | 0.3275 | 0.2122 | 0.2122 | 0.2268 |
| DUDE | bm25 | 0.0503 | 0.5025 | 0.3641 | 0.3641 | 0.3913 |
| DUDE | tfidf | 0.0457 | 0.4575 | 0.2939 | 0.2939 | 0.3282 |
| DUDE | dense_cos | 0.0365 | 0.3650 | 0.2303 | 0.2303 | 0.2590 |
| DUDE | dense_dot | 0.0365 | 0.3650 | 0.2303 | 0.2303 | 0.2590 |
| DUDE | hybrid_rrf | 0.0488 | 0.4875 | 0.3227 | 0.3227 | 0.3559 |
| MP-DocVQA | bm25 | 0.0570 | 0.5700 | 0.3571 | 0.3571 | 0.4023 |
| MP-DocVQA | tfidf | 0.0490 | 0.4900 | 0.2879 | 0.2879 | 0.3284 |
| MP-DocVQA | dense_cos | 0.0385 | 0.3850 | 0.2327 | 0.2327 | 0.2639 |
| MP-DocVQA | dense_dot | 0.0385 | 0.3850 | 0.2327 | 0.2327 | 0.2639 |
| MP-DocVQA | hybrid_rrf | 0.0528 | 0.5275 | 0.3260 | 0.3260 | 0.3668 |

![By domain](figures/by_domain.png)

Cross-encoder reranking (200 test queries, 30 candidates each):

| Stage | P@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|
| before bm25 | 0.0480 | 0.3304 | 0.3304 | 0.3612 |
| after bm25_ce | 0.0450 | 0.2963 | 0.2963 | 0.3332 |
| before dense_cos | 0.0285 | 0.1733 | 0.1733 | 0.1955 |
| after dense_ce | 0.0355 | 0.2476 | 0.2476 | 0.2734 |
| before hybrid_rrf | 0.0450 | 0.2610 | 0.2610 | 0.3005 |
| after hybrid_ce | 0.0405 | 0.2758 | 0.2758 | 0.3072 |

![Reranking](figures/rerank.png)

ColBERT-style MaxSim reranking (60 test queries, 10 dense candidates each):

| Stage | P@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|
| before | 0.0283 | 0.1452 | 0.1452 | 0.1786 |
| after | 0.0283 | 0.1758 | 0.1758 | 0.2022 |

### 7.4 Assignment example queries

Programmatic relevance labels were built from the corpus itself for the
assignment's four example queries (revenue guidance, indemnification, the
cash-flow phrase, and the net-income chart query). These labels are
keyword/ layout based, not human judgements, so this table is a sanity check
rather than a gold benchmark.

| Model | P@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.3500 | 0.2000 | 0.6061 | 0.3853 |
| dense_cos | 0.2750 | 0.0751 | 0.3312 | 0.2422 |
| hybrid_rrf | 0.3000 | 0.1554 | 0.7083 | 0.3388 |
| boolean_phrase | 0.5000 | 0.7426 | 1.0000 | 0.4928 |

`boolean_phrase` is evaluated only on the quoted cash-flow query (the only
custom query containing a phrase), so its row covers one query and is not
directly comparable to the four-query rows.

### 7.5 Analysis

Dense retrieval beats BM25 on 115 test queries, BM25 beats dense on 396, and the remaining 689 tie. On aggregate nDCG@10 BM25 scores 0.3789, hybrid RRF 0.3165 and dense 0.2248. Dense wins numeric and table questions whose wording differs from the page (e.g. "What was the net sales from EMEA in 2019?"); BM25 wins where the query shares exact identifiers, table labels or legal boilerplate with the page. RRF keeps both behaviours but dilutes BM25's strong exact matches with dense noise, so it sits between the two and does not beat BM25. On this collection BM25 is the best default; dense or hybrid is justified only when queries are expected to paraphrase. Cross-encoder reranking moves nDCG@10 from 0.3612 to 0.3332 for BM25, 0.1955 to 0.2734 for dense and 0.3005 to 0.3072 for hybrid. It closes part of dense's gap but no reranked run beats plain BM25.

## 8. Phase 5 — Multimodal extension

- **Text modality**: BGE embeddings of OCR page text.
- **Image modality**: CLIP `openai/clip-vit-base-patch32` embeddings of page
  renders. The image index covers TAT-DQA pages that contain table or image
  layouts (4,563 pages), i.e. the visually rich financial pages.
- **Late fusion**: normalised text and image scores combined as
  `alpha * text + (1 - alpha) * image`; `alpha` is tuned on the dev split.
  Late fusion is used because the modalities have different dimensionalities
  and score scales.

Required query:
`Find documents showing year-over-year net income trends with supporting financial chart evidence.`

The demo returns the fused ranking with the page render, OCR snippet and score.

| Modality | P@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|
| image | 0.0000 | 0.0006 | 0.0006 | 0.0000 |
| text | 0.0240 | 0.1210 | 0.1210 | 0.1450 |
| late | 0.0240 | 0.1201 | 0.1201 | 0.1448 |

Dev-tuned text weight alpha = 0.80; 150 finance test queries whose positive pages are in the CLIP subset.

Image-only retrieval scores 0.0 nDCG@10: whole-page CLIP embeddings capture visual
layout rather than the chart semantics the queries ask for. Late fusion at
alpha = 0.80 is therefore text-dominated and essentially matches text-only
performance (0.1448 vs 0.1450). This is a negative but informative result;
crop-level chart indexing is the obvious next step.

## 9. Limitations

- OCR errors remain on low-quality scans, dense tables, and charts. Financial
  numbers can be misread (e.g. `1` vs `l`), which affects numeric queries.
- Relevance labels are page-level; the dataset does not label exact answer
  spans for every query.
- The train release has no CUAD-style clause annotations. Legal evaluation uses
  DUDE contract/court queries and qualitative inspection of the example queries
  in §4.4; it is not a clause-classification benchmark.
- CLIP is applied to whole page renders, not individual chart crops, so small
  charts can be diluted by surrounding text. Layout boxes are retained for
  future crop-level indexing.
- CPU-only execution limits model size and batch throughput.

## 10. Reproduction

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/extract_pages.py
.\.venv\Scripts\python.exe scripts/ocr_pages.py --workers 4
.\.venv\Scripts\python.exe scripts/build_corpus.py
.\.venv\Scripts\python.exe scripts/build_text_indexes.py
.\.venv\Scripts\python.exe scripts/build_dense.py
.\.venv\Scripts\python.exe scripts/build_clip.py --domains TAT-DQA --layouts table,image
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## 11. References

- MMDocIR: Benchmarking Multimodal Retrieval for Long Documents.
  <https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset>
- TAT-DQA, DUDE, MP-DocVQA (contained in the MMDocIR train release).
- BGE embeddings: `BAAI/bge-small-en-v1.5`.
- CLIP: `openai/clip-vit-base-patch32`.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
