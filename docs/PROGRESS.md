# Project progress

Current snapshot: 30 November 2026. This file is the quick status view. `docs/notes.md` is the dated experiment log; `docs/error_analysis.md` records query-level findings. The PDF project record is an earlier snapshot, so use the Markdown files for current status.

| Step | Why we ran or prepared it | Status and evidence | Result or next action |
|---|---|---|---|
| 00 — Download | Obtain the NTCIR-19 English corpus, queries, and qrels once | Completed on Kaggle; checksums passed | 7.47 GB corpus downloaded; notebook `tot-00-download` |
| 01 — Index | Build reusable BM25 index and establish the original-query baseline | Completed; full-run notebook export and private Kaggle dataset verified | 6,407,814 pages; index dataset version 1, 26.49 GB; dev DCG 0.0728 |
| 02 — Baselines | Compare BM25 with pseudo-relevance feedback | Completed; exact metrics and 500 per-query rows saved under `results/baselines/` | BM25 DCG 0.0728; RM3 DCG 0.0338. RM3 helped 19 queries and harmed 132; see `docs/error_analysis.md` |
| 03 — Rule variants | Create a fixed candidate set without using qrels | Completed; manifest under `results/variants/` records rule commit `ebacd61` | Four types per query; 16,000 train and 2,000 dev rows, no duplicate text within a query |
| 04 — Variant oracle | Test each variant with BM25 and measure the headroom for selection | Completed on Kaggle in about 170 minutes; exact metrics and 500 per-query rows saved under `results/variants/` | Original DCG 0.0728; best fixed type (keywords) 0.2170; oracle 0.2395. QPP must be compared with keywords, not just original |
| 05 — LLM dev variants | Queue independent GPU work early and test two rewrite prompts before scaling to train | Pilot notebook prepared; no Kaggle run result yet | Run on Kaggle GPU, inspect 1,000 cached rewrites and manifest |
| 06 — Score-only QPP | Test label-free post-retrieval selectors using the saved rule-variant runs | Completed locally on dev; exploratory predictors and selections saved under `results/variants/` | Best of these predetermined methods: DCG 0.1924, below fixed keywords 0.2170 |
| 07 — Pre-retrieval QPP | Test IDF, ICTF, SCQ, and SCS using Lucene index statistics | Kaggle CPU notebook prepared; no run result yet | Attach index, Notebook 03 output, and Notebook 04 output; report all predictors |

## Current research status

- **RQ1 (variants and oracle):** Rule-based candidate experiment complete. Keywords closed 86.5% of the original-to-oracle DCG gap; only 0.0225 DCG remains between the best fixed type and the oracle. LLM variants are still pending.
- **RQ2 (unsupervised QPP):** First score-only post-retrieval predictors completed; none beats the fixed keywords rule. Pre-retrieval index-statistics predictors are prepared for Kaggle and not yet run.
- **RQ3 (supervised selector):** Not run. Train-only labels and feature extraction are needed before fitting a model; dev remains the evaluation set.
- **RQ4 (fusion and language transfer):** Not run; extension after core RQs.
- **Related work:** The two papers cited in the proposal presentation and other ToT studies are mapped to our experiments in `docs/related_work.md`.

## Recording rule for each next run

Record the notebook/version and date, question tested, input dataset and code revision, parameters, output files, aggregate and per-query results, failures or warnings, interpretation, and the next decision. Keep large indexes and TREC run files outside Git; commit small metrics, manifests, analysis, and code under Jainil Patel's Git identity.
