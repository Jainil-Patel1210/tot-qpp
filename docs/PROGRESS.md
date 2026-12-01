# Project progress

Current snapshot: 1 December 2026. This file is the quick status view. `docs/notes.md` is the dated experiment log; `docs/error_analysis.md` records query-level findings. The PDF project record is an earlier snapshot, so use the Markdown files for current status.

| Step | Why we ran or prepared it | Status and evidence | Result or next action |
|---|---|---|---|
| 00 — Download | Obtain the NTCIR-19 English corpus, queries, and qrels once | Completed on Kaggle; checksums passed | 7.47 GB corpus downloaded; notebook `tot-00-download` |
| 01 — Index | Build reusable BM25 index and establish the original-query baseline | Completed; full-run notebook export and private Kaggle dataset verified | 6,407,814 pages; index dataset version 1, 26.49 GB; dev DCG 0.0728 |
| 02 — Baselines | Compare BM25 with pseudo-relevance feedback | Completed; exact metrics and 500 per-query rows saved under `results/baselines/` | BM25 DCG 0.0728; RM3 DCG 0.0338. RM3 helped 19 queries and harmed 132; see `docs/error_analysis.md` |
| 03 — Rule variants | Create a fixed candidate set without using qrels | Completed; manifest under `results/variants/` records rule commit `ebacd61` | Four types per query; 16,000 train and 2,000 dev rows, no duplicate text within a query |
| 04 — Variant oracle | Test each variant with BM25 and measure the headroom for selection | Completed on Kaggle in about 170 minutes; exact metrics and 500 per-query rows saved under `results/variants/` | Original DCG 0.0728; best fixed type (keywords) 0.2170; oracle 0.2395. QPP must be compared with keywords, not just original |
| 05 — LLM dev variants | Queue independent GPU work early and test two rewrite prompts before scaling to train | Completed on T4 GPU; executed notebook and raw variants saved | 1,000 nonempty rewrites in 37.7 minutes; 148/500 keyword rewrites are one whitespace token, so evaluate normalization |
| 06 — Score-only QPP | Test label-free post-retrieval selectors using the saved rule-variant runs | Completed locally on dev; exploratory predictors and selections saved under `results/variants/` | Best of these predetermined methods: DCG 0.1924, below fixed keywords 0.2170 |
| 07 — Pre-retrieval QPP | Test IDF, ICTF, SCQ, and SCS using Lucene index statistics | Completed on Kaggle CPU in about 100 seconds (reported); executed notebook and all outputs saved | Best: SCQ average DCG 0.216915, just below fixed keywords 0.216977; no tested predictor beats the fixed rewrite |
| 08 — Train retrieval batch | Obtain train-only relevance outcomes and post-retrieval features for RQ3 | Batch 0 completed; executed notebook, 2,000 rows, and manifest saved under `results/train/` | Train batch 0 DCG: original 0.1083, keywords 0.2890, oracle 0.3208; next fit a train-only selector |
| 09 — LLM variant evaluation | Measure whether LLM rewrites help retrieval and whether keyword normalization helps | Completed on Kaggle CPU; 1,500 rows and executed notebook saved; retrieval cell took 9h50m | LLM description DCG 0.2882; normalized keywords 0.2753; raw keywords 0.2561; all exceed rule keywords 0.2170 |
| 10 — Supervised rule selector pilot | Test whether a model trained on 500 train qids can choose among four rule variants | Completed locally; five-fold train-qid CV chose ridge over forest; code and dev selections saved | Dev DCG 0.1987, below fixed keywords 0.2170; revisit after LLM retrieval creates new candidates |
| 11 — LLM train variants | Generate the same LLM candidates for the 500 train qids already retrieved in Notebook 08 | Completed on Kaggle GPU; manifest and 1,000 rewrites saved | 40.67-minute generation; model revision and qid hash match dev recipe and Notebook 08 train batch |
| 12 — LLM train retrieval | Obtain labels and score features for the targeted supervised selector | Completed checkpointed Kaggle CPU run in 3h09m; executed notebook and all 1,000 rows validated | Train DCG: normalized LLM keywords 0.3482, LLM description 0.3940, two-variant oracle 0.4648; no fallback searches |
| 13 — Targeted score-only QPP | Recheck five predetermined score predictors on rule keywords and the two LLM candidates | Completed locally using saved dev scores; all methods reported | Best DCG 0.2849, below fixed LLM description 0.2882 |
| 14 — Targeted supervised selector | Choose among rule keywords and two LLM variants using train-only labels | Completed locally on 500 train and 500 dev qids | Train CV chose ridge; dev DCG 0.3008 versus fixed LLM description 0.2882; paired 95% bootstrap interval for gain crosses zero |
| 15 — Nested selector validation | Test the complete model-selection procedure on held-out train folds | Completed locally; five outer qid-group folds, four inner qid-group folds, 500 unique held-out decisions validated | Nested DCG 0.3990 versus fixed LLM description 0.3940; gain 0.0049 with 95% bootstrap interval [-0.0136, 0.0235] |
| 16 — Independent LLM rewrites | Generate the same pinned rewrites for untouched train qids 0501–1000 | Completed and validated; 1,000 distinct nonempty rewrites in 40.2 minutes, no notebook errors | Ready for Notebook 17 CPU retrieval; generation alone supplies no new retrieval metrics |
| 17 — Independent targeted retrieval | Search only rule keywords, normalized LLM keywords, and LLM descriptions on those 500 qids | Kaggle CPU notebook prepared; depends on Notebook 16; 16-query outcome and ranked-list checkpoints | Provides 1,500 rank/score-feature rows and top-1,000 page IDs for an untouched test and fixed fusion analysis |
| 18 — Frozen-selector test | Apply the previously fitted batch-00 ridge to batch-01 features | Local CPU notebook prepared; depends on Notebook 17 output | Compare with fixed LLM description, paired uncertainty, and oracle without retraining |

## Current research status

- **RQ1 (variants and oracle):** LLM description raises dev DCG to 0.2882 from rule-keyword 0.2170. A targeted oracle over rule keywords, normalized LLM keywords, and LLM descriptions reaches 0.3891, leaving 0.1009 DCG of selection headroom. All seven tested candidates yield oracle DCG 0.3964.
- **RQ2 (unsupervised QPP):** Rule-only score and index-statistics predictors did not beat fixed rule keywords. On the targeted rule/LLM candidate set, five predetermined score predictors also failed to beat fixed LLM description (best 0.2849 versus 0.2882). This remains a negative result for these methods, not all possible QPP.
- **RQ3 (supervised selector):** The rule-only pilot reached dev DCG 0.1987, below fixed keywords 0.2170. The targeted three-candidate selector chose ridge using train-only grouped CV (0.4065 versus fixed description 0.3940), then reached dev DCG 0.3008 versus fixed description 0.2882 and oracle 0.3891. The dev gain is 0.0126 DCG; its paired 95% bootstrap interval is [-0.0044, 0.0301]. Nested validation of the full model-choice procedure on train qids reached 0.3990 versus 0.3940, gain 0.0049, interval [-0.0136, 0.0235]. Both intervals include zero. Dev S@100 and S@1000 declined by 0.020 and 0.024. A reliable selection gain has not been established.
- **Model artifact:** The selected ridge model's 17 coefficients, intercept, feature order, and scaling parameters are saved in `results/models/targeted-ridge-weights.json`. Reconstructed predictions matched all 1,500 saved dev predictions to numerical precision, with no selection mismatches.
- **Conservative-switch pilot:** A train-only nested margin screen reached DCG 0.4006 versus fixed description 0.3940, with a paired interval [-0.0077, 0.0208]. The margin varied across folds and did not establish a stronger result, so the previously frozen ridge remains the primary model for batch 01.
- **RQ4 (fusion and language transfer):** Not run; extension after core RQs.
- **Related work:** The two papers cited in the proposal presentation and other ToT studies are mapped to our experiments in `docs/related_work.md`.
- **Improvement plan:** `docs/IMPROVEMENT_ROADMAP.md` separates candidate coverage, ranking, selection, and compute cost; it prioritizes the frozen held-out test, fixed rank fusion, and a controlled rewrite/model pilot.

## Next decisions

1. Write the report around the strong, reproducible variant-generation result and the qualified QPP/selection findings. Include paired uncertainty and the success-cutoff tradeoffs; do not present the 0.0126 dev DCG gain as established.
2. Run Notebook 17 with the validated Notebook 16 output, Notebook 03 output, and private index Dataset; then apply the frozen model weights locally. Do not tune on this new batch before recording its held-out result.
3. Analyze fixed rank fusion as a secondary comparator using Notebook 17's ranked lists. Language transfer remains optional scope. The earlier compact relevance ranks alone cannot evaluate fusion.

## Recording rule for each next run

Record the notebook/version and date, question tested, input dataset and code revision, parameters, output files, aggregate and per-query results, failures or warnings, interpretation, and the next decision. Keep large indexes and TREC run files outside Git; commit small metrics, manifests, analysis, and code under Jainil Patel's Git identity.
