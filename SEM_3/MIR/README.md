# Financial & Legal Enterprise Search Engine

Hybrid multimodal retrieval over the finance/legal/regulatory shards of
[`MMDocIR/MMDocIR_Train_Dataset`](https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset):
TAT-DQA annual reports, DUDE legal/general documents, and MP-DocVQA
industry/regulatory documents.

> **Before you begin:** download the three parquet shards and the three
> annotation files manually from the dataset repository and place them in the
> local layout shown below. This code-only bundle does not include a downloader.

## Phase 1 — Classical retrieval

Run Phase 1 from the project root with Python 3.10 or later. The demo uses seven
synthetic financial and legal pages and needs only NLTK and its English
stopwords.

```powershell
python -m pip install "nltk>=3.9"
python -m nltk.downloader -d data/nltk_data stopwords
python scripts/phase1_search.py --demo --top-k 3
```

The demo compares TF-IDF and BM25 on two original queries, then runs a Boolean
expression and the required cash-flow phrase query. The assignment write-up
records the methods and results in [report/phase1.md](report/phase1.md).

For the full MMDocIR corpus, use the file placement below. Install
`pyarrow`, `Pillow`, `tqdm`, `winocr` and `datasets` in the same Python
environment as NLTK. With the English Windows OCR language pack available,
run each command after the preceding one succeeds.

```powershell
python scripts/extract_pages.py
python scripts/ocr_pages.py
python scripts/build_corpus.py
python scripts/build_text_indexes.py
python scripts/phase1_search.py --top-k 5
```

`phase1_search.py` reads `data/processed/docs.jsonl` by default and builds
the two lexical indexes in memory. `build_text_indexes.py` also writes the
indexes to the team's `data/indexes/` layout for the app and later phases. Use
`--docs path/to/pages.jsonl` for an alternate text corpus with `doc_id` and
`text` in each record. A corpus that has already been through OCR can go straight
to search.

```powershell
python scripts/phase1_search.py --method bm25 --query 'supplier indemnity after material breach'
python scripts/phase1_search.py --method boolean --query '"consolidated statements of cash flows"'
```

## Folder structure

```text
MIR CODE ONLY/
├── README.md
├── requirements.txt
├── app/
│   └── streamlit_app.py
├── scripts/                          # build, evaluation and report scripts
├── src/
│   └── finlegal_ir/                  # nine retrieval/metrics modules
├── tests/
│   └── test_core.py
├── report/                           # template, results, figures
└── data/                             # NOT INCLUDED [you can download it from the given link]
    ├── raw/
    │   └── mmdocir/
    │       ├── parquet/              # the parquet files
    │       └── annotations_top1_negative/
    ├── processed/                    # docs, queries, pages, OCR
    ├── indexes/                      # sparse, dense and CLIP indexes
    └── queries/                      # custom_queries.jsonl
```

The six files under `data/raw/mmdocir/` are the only files you download
manually. Everything under `data/processed/`, `data/indexes/`, and
`data/queries/` is produced by the build commands below.

## Corpus

| Shard | Pages | Queries | Role |
|---|---:|---:|---|
| TAT-DQA | 6,102 | 14,249 | Financial annual reports, tables, charts |
| DUDE | 3,906 | 2,715 | Agreements, court documents, forms |
| MP-DocVQA | 4,931 | 6,122 | Industry/regulatory documents |
| **Total** | **14,939** | **23,086** | |

The Train parquet stores page images plus layout boxes, not text, so every page
is OCR'd with Windows.Media.Ocr before indexing.

## Dataset download and placement

Download these six files from
[`MMDocIR/MMDocIR_Train_Dataset`](https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset)
(about 16.7 GB for the parquet files and 6 MB for the annotations):

| Remote file | Required local path |
|---|---|
| `parquet/TAT-DQA_filter.parquet` | `data/raw/mmdocir/parquet/TAT-DQA_filter.parquet` |
| `parquet/DUDE_filter.parquet` | `data/raw/mmdocir/parquet/DUDE_filter.parquet` |
| `parquet/MP-DocVQA_filter.parquet` | `data/raw/mmdocir/parquet/MP-DocVQA_filter.parquet` |
| `annotations_top1_negative/TAT-DQA_train.jsonl` | `data/raw/mmdocir/annotations_top1_negative/TAT-DQA_train.jsonl` |
| `annotations_top1_negative/DUDE_train.jsonl` | `data/raw/mmdocir/annotations_top1_negative/DUDE_train.jsonl` |
| `annotations_top1_negative/MP-DocVQA_train.jsonl` | `data/raw/mmdocir/annotations_top1_negative/MP-DocVQA_train.jsonl` |

Create the directories with:

```powershell
New-Item -ItemType Directory -Force data\raw\mmdocir\parquet
New-Item -ItemType Directory -Force data\raw\mmdocir\annotations_top1_negative
```

The filenames must match exactly. `run_pipeline.py` checks these paths and will
wait indefinitely if the parquet files are elsewhere.

Requirements:

- Windows 10/11 with the English OCR language pack (`winocr` /
  `Windows.Media.Ocr`).
- Python 3.10+ (tested with 3.13) with `python` on PATH.
- About 24 GB free disk: 16.7 GB raw data, ~7 GB extracted pages, ~0.1 GB indexes.
- Internet access for the Python packages and for downloading the models on
  first use.

## Setup and full rebuild

From PowerShell in the project root, create the environment once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
```

Then run the build in this order:

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py       # extract + OCR
.\.venv\Scripts\python.exe scripts/build_corpus.py
.\.venv\Scripts\python.exe scripts/build_custom_qrels.py
.\.venv\Scripts\python.exe scripts/build_text_indexes.py
.\.venv\Scripts\python.exe scripts/build_dense.py
.\.venv\Scripts\python.exe scripts/build_clip.py
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe scripts/make_report.py
```

After `build_corpus.py`, `data/processed/` must contain
`queries_TAT-DQA.jsonl`, `queries_DUDE.jsonl`, and `queries_MP-DocVQA.jsonl`.
If one is missing, its annotation JSONL was not found and evaluation will fail.

`evaluate.py` runs all stages. On a slow CPU each stage can be run and
resumed separately: `--stages base`, `rerank`, `colbert`, `multimodal`, `custom`.

The models (`BAAI/bge-small-en-v1.5`, `openai/clip-vit-base-patch32`, and
`cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded automatically on first
use and then cached.

## Demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The app loads the indexes built above from `data/processed/` and
`data/indexes/`; it does not need the raw parquet files at runtime.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

## Components

- `preprocess.py` — NFKC normalization, regex tokenizer, stopword removal
  (negations kept), Snowball stemming, optional WordNet lemmatization.
- `indexes.py` — inverted index, positional index, TF-IDF cosine, BM25.
- `boolean.py` — `AND`/`OR`/`NOT`, parentheses, quoted phrase queries.
- `dense.py` — BGE bi-encoder, cosine and dot-product top-k, RRF fusion.
- `colbert.py` — ColBERT-style MaxSim late interaction reranker.
- `rerank.py` — cross-encoder two-stage reranking.
- `multimodal.py` — CLIP page-image index and late fusion.
- `metrics.py` — P@k, Recall@k, MAP, MRR, nDCG@k.

See `report/report.md` for results and analysis. Its reproduction section
mirrors the original full project, where `scripts/download_data.py` fetched the
shards; in this bundle, use the manual placement step above instead.
