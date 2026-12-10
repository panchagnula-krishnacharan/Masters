# Phase 1 — Classical retrieval

The search engine returns evidence at the page level, using the team project's
MMDocIR corpus and stable page IDs. The project ingests TAT-DQA, DUDE and
MP-DocVQA from Hugging Face. The inherited extraction and Windows OCR scripts
produce page text in `data/processed/docs.jsonl` from images stored in the
Parquet shards. [MMDocIR Train Dataset](https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset)

## Implementation

| Component | Implementation |
| --- | --- |
| Preprocessing | Apply Unicode NFKC normalization, remove soft hyphens, lowercase, tokenize with a regular expression, remove English stopwords and apply Snowball stemming. The tokenizer retains decimals and internal hyphens. The default stopword policy retains negations such as `no` and `without`. |
| Inverted index | Map each normalized stem to page positions in the corpus list and term frequencies. Store page lengths and compute document frequency from each term's postings. |
| Positional index | Map each normalized stem to corpus page indexes and zero-based token offsets within each page. Include stopwords to preserve wording and adjacency. |
| Boolean retrieval | Apply Boolean set operations over postings. Precedence is `NOT`, `AND`, then `OR`. Parentheses override precedence and adjacent operands imply `AND`. |
| Phrase retrieval | A quoted phrase requires a match at consecutive token offsets in the same page. Matching uses normalized and stemmed tokens, so spelling case and common inflections can vary. |
| TF-IDF | Weight terms with sublinear term frequency `1 + ln(tf)` and smoothed inverse document frequency `1 + ln((N + 1)/(df + 1))`. Rank candidates by cosine similarity. |
| BM25 | Use `k1 = 1.5` and `b = 0.75` with positive smoothed IDF. Saturate repeated term contributions and normalize by page length relative to the corpus average. |

## Demonstration results

The demo uses seven synthetic page records. It indexed 75 terms in the
inverted index and 95 in the positional index.

| Query | Method | Returned page IDs in order |
| --- | --- | --- |
| subscription sales expansion and gross margin outlook | TF-IDF | `demo:earnings-release:2` (0.5750), `demo:annual-report:4` (0.4200) |
| subscription sales expansion and gross margin outlook | BM25 | `demo:earnings-release:2` (7.1510), `demo:annual-report:4` (5.2221) |
| supplier indemnity and termination remedies after material breach | TF-IDF | `demo:vendor-agreement:7` (0.6319), `demo:employment-agreement:3` (0.5214) |
| supplier indemnity and termination remedies after material breach | BM25 | `demo:vendor-agreement:7` (7.6344), `demo:employment-agreement:3` (6.1354) |
| `(indemnity OR indemnification) AND breach AND NOT employment` | Boolean | `demo:vendor-agreement:7` |
| `"consolidated statements of cash flows"` | Phrase | `demo:annual-report:12` |

Both ranked models put the earnings release first even though its sales
expansion concerns hardware. They match the query's wording and miss that the
annual report's “sales expanded” more directly describes subscriptions. This
illustrates vocabulary mismatch and the limits of term overlap for identifying
relationships. In the legal query, `supplier` helps bring the contract clause
to the top. The Boolean expression explicitly removes the employment agreement.
The phrase query excludes the audit summary because it has “consolidated
statements and cash flows”, with a different token at the third position.
TF-IDF and BM25 scores have different scales. Use the within-model ordering to
compare their rankings.

The [team's prior evaluation](report.md#73-results) on 1,200 test queries
reported a higher nDCG@10 for BM25 (0.3789) than for TF-IDF (0.3112). The
prior evaluation used the full corpus and is separate from the demonstration
above.

## MMDocIR sample check

I extracted and OCR'd four original pages per training shard, then ran the CLI
on the combined JSONL. All 12 pages produced text. The sample had 944 terms in
the inverted index and 1,019 terms in the positional index.

| Check | Observed result |
| --- | --- |
| Financial query from the demo | Both ranked methods put `TAT-DQA:quicklogic-corporation_2019:9` first. |
| Legal query from the demo | Both ranked methods put `MP-DocVQA:mtyj0226:2` first on partial term overlap. |
| Legal Boolean expression and required cash-flow phrase | Both returned zero pages in the sample. |
| `"information about our executive officers and directors"` | Matched `TAT-DQA:quicklogic-corporation_2019:12`, which contains the section heading. |

This sample checks the OCR-to-search path. Its first four pages per shard are
too few to estimate corpus-wide quality. The full training shards were absent
from the assignment workspace, so this run used 12 source pages.

## Reproduction

```powershell
python -m nltk.downloader -d data/nltk_data stopwords
python scripts/phase1_search.py --demo --top-k 3
python -m pytest tests -q
```

For the full-corpus run, follow the MMDocIR file placement and OCR instructions
in the [project README](../README.md). The demo results measure retrieval
behavior on the seven-page fixture.
