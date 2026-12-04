# QPP-Based Query Variant Selection for Tip-of-the-Tongue Retrieval

IT550 Information Retrieval course project — Dhirubhai Ambani University (Prof. Sandip Modha), 2026-27.
Author: Jainil Patel.

## Problem

In **Tip-of-the-Tongue (ToT) retrieval**, a user remembers something about an item (a movie, book, game, place…)
but not its name, and writes a long, vague, partly wrong description. The system must find the single correct
Wikipedia page among millions.

**Query Performance Prediction (QPP)** estimates how well a query will perform without relevance judgments.

This project generates several reformulations (*variants*) of each ToT query and uses QPP to pick the variant most
likely to retrieve the correct item. It extends *Can QPP Choose the Right Query Variant?* (Arabzadeh et al.,
SIGIR 2026, [arXiv:2604.22661](https://arxiv.org/abs/2604.22661)) from RAG on TREC data to the
**NTCIR-19 ToT** task, and adds a **supervised selector**.

## Research questions

- **RQ1:** Do reformulated variants of ToT queries beat the original query, and how big is the oracle gap?
- **RQ2:** Can unsupervised pre-/post-retrieval QPP pick the best variant per query? Do the SIGIR '26 findings transfer?
- **RQ3:** Does a supervised selector over QPP features and variant type close more of the oracle gap? Grouped training-query validation selected ridge regression.
- **RQ4:** How does selection compare with reciprocal rank fusion (RRF)? Language transfer remains outside the completed scope.

## Data

NTCIR-19 Tip-of-the-Tongue, English subset: 6,407,814 Wikipedia pages; 4,000 train + 500 dev queries with qrels.
Results are reported on **dev** and a separate 500-query holdout within public train (qids 0501–1000). The holdout is not an official hidden test set.

- Guidelines: https://ntcir-tot.github.io/guidelines
- Data: https://zenodo.org/records/18777084

Data, indexes and run files are **not** stored in this repo (see `.gitignore`).

## Compute

Experiments run on Kaggle notebooks (CPU for indexing/retrieval/QPP, GPU for LLM variant generation and semantic reranking). Model fitting and saved-result analyses run locally.
The BM25 index is built once by `notebooks/01_build_index.ipynb` and stored as a private Kaggle Dataset
that later notebooks attach.

## Reproducing

| Step | Notebook | Hardware | Output |
|---|---|---|---|
| 0 | `00_download_data.ipynb` | Kaggle CPU (commit run) | Corpus, queries, qrels (about 7.5 GB) as notebook output |
| 1 | `01_build_index.ipynb` | Kaggle CPU (commit run) | BM25 index dataset, BM25 dev baseline |
| 2 | `02_bm25_rm3_baselines.ipynb` | Kaggle CPU | BM25 / RM3 runs and per-query metrics |
| 3 | `03_rule_variants.ipynb` | Kaggle CPU | four deterministic variants per train/dev query (JSONL) |
| 4 | `04_rule_variant_oracle.ipynb` | Kaggle CPU | BM25 runs for dev variants; oracle and per-query comparison |
| 5 | `05_llm_variants_dev.ipynb` | Kaggle GPU | two cached LLM variants for each dev query (pilot) |
| 6 | `06_score_qpp_selection.ipynb` | Local CPU | exploratory score-only QPP selectors on saved dev runs; implementation in `py_sources/06_score_qpp_selection.py` |
| 7 | `07_pre_qpp_selection.ipynb` | Kaggle CPU | index-statistics QPP selectors on rule variants |
| 8 | `08_train_rule_retrieval.ipynb` | Kaggle CPU | first 500 train-query retrieval labels and score features for supervised selection |
| 9 | `09_llm_variant_eval.ipynb` | Kaggle CPU | compare raw and normalized LLM keywords with LLM descriptions |
| 10 | `10_supervised_rule_selector.ipynb` | Local CPU | pilot selector trained on 500 train queries, evaluated on dev |
| 11 | `11_llm_variants_train_batch.ipynb` | Kaggle GPU | same two LLM rewrites for train qids 0001–0500, aligned with Notebook 08 |
| 12 | `12_train_llm_retrieval.ipynb` | Kaggle CPU | retrieve normalized LLM keywords and descriptions; checkpoint every 16 queries |
| 13 | `13_targeted_score_qpp.ipynb` | Local CPU | exploratory score-only QPP on rule keywords and the two LLM candidates |
| 14 | `14_targeted_supervised_selector.ipynb` | Local CPU | train-only model choice among three targeted candidates; completed after Notebook 12 |
| 15 | `15_nested_cv_validation.ipynb` | Local CPU | five outer and four inner query-group folds validate the full selection procedure on train only |
| 16 | `16_heldout_llm_variants.ipynb` | Kaggle GPU | completed: pinned LLM rewrites for independent train qids 0501–1000 |
| 17 | `17_heldout_targeted_retrieval.ipynb` | Kaggle CPU | completed: three targeted variants for qids 0501–1000, with checkpoints |
| 18 | `18_heldout_frozen_selector.ipynb` | Local CPU | completed: original fitted ridge applied without retraining; fixed RRF evaluated separately |
| 19–20 | Model-size pilot and retrieval | Kaggle GPU, then CPU | completed: controlled 3B/7B and precision comparisons on 100 train queries |
| 21 | RRF cross-encoder reranking | Kaggle GPU | completed: exploratory DCG 0.2704 vs RRF 0.2638; paired gain interval includes zero |
| 22 | Text-only selector | Local CPU | completed: exploratory grouped train CV; no established quality gain |
| 23 | `23_saved_fusion_pilot.ipynb` | Local CPU | completed: 11 saved-score/list configurations; hybrid fusion promising on examined batch01, round-robin tails hurt coverage |
| 24 | `24_confirmation_llm_variants.ipynb` | Kaggle GPU | prepared: unchanged rewrites for fresh qids1001–1500, with frozen hybrid-confirmation protocol; attach only the private index Dataset |

## Results (dev, 500 queries)

| Run | DCG | RR | S@10 | S@100 |
|---|---|---|---|---|
| BM25 (original query) | 0.0728 | 0.0371 | 0.064 | 0.134 |
| BM25 + RM3 (10 terms, 10 docs, weight 0.5) | 0.0338 | 0.0175 | 0.028 | 0.064 |
| BM25 + clean variant | 0.1285 | 0.0755 | 0.108 | 0.228 |
| BM25 + keywords variant | 0.2170 | 0.1400 | 0.220 | 0.416 |
| BM25 + salient sentences variant | 0.0822 | 0.0368 | 0.054 | 0.170 |
| Rule-variant oracle (per-query best DCG) | 0.2395 | 0.1570 | 0.238 | 0.470 |
| Score-only QPP: top-100 score spread / mean | 0.1924 | 0.1230 | 0.198 | 0.372 |
| Pre-retrieval QPP: average SCQ | 0.2169 | 0.1400 | 0.220 | 0.414 |
| Supervised score-and-type pilot | 0.1987 | 0.1268 | 0.206 | 0.376 |
| LLM keywords (raw) | 0.2561 | 0.1787 | 0.268 | 0.462 |
| LLM keywords (normalized) | 0.2753 | 0.1918 | 0.286 | 0.486 |
| LLM description | **0.2882** | 0.1926 | **0.308** | **0.556** |
| Targeted three-variant oracle (rule keywords + two LLM variants) | 0.3891 | 0.2932 | 0.434 | 0.672 |
| Targeted score-only QPP: mean-normalized score spread | 0.2849 | 0.1994 | 0.304 | 0.514 |
| Targeted supervised selector: ridge chosen by train CV | 0.3008 | 0.2147 | 0.308 | 0.536 |

## Ten-minute presentation

The [editable PowerPoint](docs/presentation/IR_Project_Presentation_Final.pptx) and [PDF](docs/presentation/IR_Project_Presentation_Final.pdf) contain 12 main slides for a ten-minute talk, followed by three backup slides for questions. They cover the problem, main papers, dataset and protocol, architecture, methods, metrics, results, limitations and future work. Native speaker notes include talking points, slide timings and evidence sources. Completed fusion pilots are explicitly exploratory; Notebook 24 is excluded. The report is unchanged.

Build source: `scripts/build_presentation.mjs`; PowerPoint PDF/render export: `scripts/render_presentation.ps1`; timing plan: `docs/presentation/Presentation_Timing.json`.

## Final report

The submission version is the [final IEEE PDF](docs/report/final/IR_Project_Report.pdf) and [self-contained LaTeX source](docs/report/final/IR_Project_Report.tex). It includes Jainil Patel's student ID 202301205, the repository link at the top, six main research-paper references, and a native TikZ architecture diagram. Report dates and model-revision hashes are omitted. Completed fusion-pilot results are explicitly exploratory; queued Notebook 24 and its confirmation results are excluded.

The architecture is also supplied separately as [PNG](docs/report/final/Architecture_Diagram.png), [vector PDF](docs/report/final/Architecture_Diagram.pdf), and [standalone LaTeX](docs/report/final/Architecture_Diagram.tex). [Download the full package](docs/report/final/Final_Report_Package.zip). Build source: `scripts/finalize_report.py`. The earlier Word/LaTeX drafts below are historical snapshots.

## Earlier report draft

The [editable report](docs/report/IR_Project_Report_Draft.docx) and [PDF](docs/report/IR_Project_Report_Draft.pdf) use IEEE conference-paper style, with five tables, two figures and ten numbered references. This 3 December 2026 draft includes the completed dev, frozen-selector, fusion, model-size and exploratory semantic reranking results.

`scripts/build_report_draft.py` builds the document and figures from saved metrics using the bundled document runtime; `scripts/render_report.ps1` exports it with Microsoft Word. Source hashes are recorded in `docs/report/report_evidence.json`. All six exported pages were visually checked.

The same report is also available as a self-contained [LaTeX source](docs/report/latex/IR_Project_Report.tex) and its [compiled PDF](docs/report/latex/IR_Project_Report.pdf). It uses the `IEEEtran` conference class, with native equations, numbered citations and vector figures inside the source. Compile with pdfLaTeX twice or Tectonic; no external images or bibliography file are required. `scripts/build_report_latex.py` reproduces the conversion from the checked Word draft.

## Full project record

`docs/PROJECT_RECORD.pdf` (source: `docs/PROJECT_RECORD.md`) documents the topic choice, plan, compute per step,
progress log, problems and fixes, files, formulas, timeline and next steps.
For the current status, start with `docs/PROGRESS.md`; the PDF is an earlier project snapshot.
`docs/related_work.md` records the literature check and the project's contribution relative to prior ToT rewriting work.
`docs/qpp_methods.md` defines the current QPP predictors and evaluation protocol.
`docs/IMPROVEMENT_ROADMAP.md` analyzes the measured bottlenecks and prioritizes controlled follow-up experiments, including a 7B rewriter pilot.

The first 500-query **train** batch is separate from the dev table above. On that batch, fixed keywords reached DCG 0.2890 and the four-variant oracle 0.3208; labels and score features are in `results/train/` for supervised modeling.
On the same train qids, normalized LLM keywords reached DCG 0.3482 and LLM descriptions 0.3940. Five-fold grouped train CV selected ridge for the three-candidate selector. Its dev gain over fixed LLM description is 0.0126 DCG; a paired bootstrap 95% interval is [-0.0044, 0.0301]. See `docs/PROGRESS.md` for the cutoff tradeoffs and next decisions.
The fitted ridge coefficients, intercept, feature order, and scaling parameters are saved as JSON in `results/models/targeted-ridge-weights.json`. The local Notebook 14 script regenerates this file from the saved train rows.
Nested cross-validation on the same 500 train qids reached DCG 0.3990 versus fixed LLM description 0.3940; its paired 95% bootstrap interval for the difference is [-0.0136, 0.0235]. This is further evidence that the selector's small gain is uncertain, not an independent external test.
The independent batch-01 Kaggle inputs and output handoff are listed in `docs/HELDOUT_BATCH_01.md`.

On the independent 500-query batch (train qids 0501–1000), frozen selection reached DCG **0.2398** versus the predeclared fixed-description baseline **0.2249**; paired gain +0.01491, 95% interval [0.00190, 0.02842]. The predeclared equal-weight RRF baseline reached **0.2638**, exceeding the selector by +0.02399 with secondary interval [0.00679, 0.04113]. These are different queries from the dev table. Normalized LLM keywords reached 0.2352 here, and the selector's small gain over that fixed type remains uncertain. See `docs/HELDOUT_BATCH_01_RESULTS.md` for all metrics and tradeoffs.

An exploratory MS MARCO MiniLM cross-encoder reranked RRF's top 100 pages for all 500 queries in 63.62 minutes on T4. DCG reached **0.2704**, but its gain over RRF has a paired 95% interval **[-0.01565, 0.02888]**, so an improvement is not established. S@10 rose from 0.292 to 0.312, S@1 fell from 0.120 to 0.116, and S@1000 stayed at 0.684. Nearly all document pairs were truncated to fit the 512-token budget. See `docs/RRF_RERANKING.md` for validation and scope.

## Repository layout

```
configs/        paths and dataset names
notebooks/      Kaggle notebooks, numbered in run order
src/totqpp/     reusable code (data loading, retrieval, QPP, selection, evaluation)
results/        small outputs only: metrics JSON, tables, plots
docs/           experiment log and error analysis
```
