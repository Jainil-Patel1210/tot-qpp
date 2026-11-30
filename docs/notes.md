# Experiment log

One entry per run: date, what ran, where, main number, anything odd.

## 2026-11-04
- Kaggle CPU notebook: 4 cores, 31 GB RAM, about 967 GB free in /tmp (shared host disk, wiped at session end), 20 GB /kaggle/working.
- Kaggle now issues a single API token instead of kaggle.json: stored as secret `KAGGLE_API_TOKEN`.
- Interactive sessions dropped twice during the Zenodo download (about 2 MB/s): moved the download to a committed notebook.

## 2026-11-05
- `00_download_data.ipynb` (commit run): corpus-en.jsonl.gz 7.47 GB in about 10.5 min (11.8 MB/s), all MD5 OK. Renamed `tot-00-download`.
- `01_build_index.ipynb`, TEST_MODE (200,000 pages): first attempt failed with Java OutOfMemoryError in the 500-query dev search.
  Fix: search in batches of 16, keep only (docid, score), `-Xmx20g`, restart the session.
- TEST_MODE passed in about 6 min. BM25 dev (200k-page index, so not a baseline): DCG 0.0085, RR 0.0051,
  S@1 0.004, S@10 0.006, S@100 0.016, S@1000 0.028. Ceiling on S@1000 is about 0.031 (200k of 6.4M pages).
- Full run (commit): converted 6.4M pages in roughly 10 min; indexed 6,407,814 pages, 0 errors, 30 min 34 s; index 25 GB.
- Full-run notebook export checked on 30 Nov: merge reduced the index from 135 to 20 files; sanity check reported 6,407,814 documents; 25 files were uploaded. Kaggle screenshots show the private `jainilpatel12/tot-en-bm25-index` dataset, version 1 (26.49 GB). The notebook saved the 500-query BM25 dev run and metrics without cell errors.

## Baseline (from the full-run notebook output)
| Run | DCG | RR | S@1 | S@10 | S@100 | S@1000 |
|---|---|---|---|---|---|---|
| BM25 (k1 0.9, b 0.4), original query, dev 500 | 0.0728 | 0.0371 | 0.026 | 0.064 | 0.134 | 0.288 |

## 2026-11-30 — BM25 and RM3 baselines
- `tot-02-bm25-rm3` completed on Kaggle CPU in about 103 minutes, with no recorded cell errors. The attached private index had 25 files and 500 dev queries.
- BM25 reproduced the earlier full-index baseline exactly to four decimals.
- RM3 (10 feedback terms, 10 feedback documents, original weight 0.5): DCG 0.0338, RR 0.0175, S@1 0.012, S@10 0.028, S@100 0.064, S@1000 0.132. These are rounded values from the exported notebook output; the exact metrics JSON has not yet been copied into this repository.
- RM3 is worse than BM25 by 0.0390 DCG on this dev set. Inspect per-query changes and the RM3 run before treating this as a research conclusion. The pip dependency messages did not stop the run.
