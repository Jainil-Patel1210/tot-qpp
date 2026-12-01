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
- RM3 (10 feedback terms, 10 feedback documents, original weight 0.5): DCG 0.03375556696803956, RR 0.017507939623048294, S@1 0.012, S@10 0.028, S@100 0.064, S@1000 0.132. Exact metrics and 500 per-query rows are saved in `results/baselines/`; the TREC run is saved locally and excluded from Git.
- RM3 is worse than BM25 by 0.03903945769628572 DCG on this dev set. Paired Wilcoxon on per-query DCG: statistic 1409, two-sided p = 8.84e-16 (uncorrected). This confirms a difference for this configuration, not its cause. The pip dependency messages did not stop the run.

## 2026-11-30 — Rule-based variant preparation
- Added four label-free variants per query: original, conversational-hedge removal, distinctive keywords, and clue-dense sentences. The same deterministic rules apply to train and dev; no qrels or dev metrics influence generation.
- Local check on all 500 dev queries produced 2,000 nonempty variants with no duplicate text within a query. Kaggle notebook `03_rule_variants.ipynb` generates both train and dev JSONL files and records the source Git commit.
- Kaggle notebook `tot-03-rule-variants` completed without cell errors in about 16 seconds. Manifest records source commit `ebacd61`, 16,000 train rows and 2,000 dev rows, four types per query, and zero duplicate texts. The generated JSONL files are saved locally under `data/variants/` (ignored by Git); the small manifest is in `results/variants/`.
- Added `04_rule_variant_oracle.ipynb` to attach both the index dataset and Notebook 03 output, retrieve each dev variant with BM25, and compute the per-query best-variant oracle. Its completed Kaggle output has not yet been received or recorded here.

## 2026-11-30 — Early GPU pilot preparation
- Prepared `05_llm_variants_dev.ipynb` so a GPU run can enter Kaggle's queue while the CPU oracle run proceeds. It uses the 500 dev queries only, no qrels, and generates two deterministic LLM rewrites per query with Qwen2.5-3B-Instruct. It records the model revision and prompt version. No GPU run has been reported yet.
- This pilot is for output quality and feasibility. Full train generation and LLM-variant retrieval remain separate later steps.

## 2026-11-30 — Rule-variant retrieval and oracle (RQ1)
- `tot-04-rule-variant-oracle` completed on Kaggle CPU in about 170 minutes with no recorded cell errors. It attached the private 25-file index and Notebook 03's dev variants, then searched 500 queries for each of four types with BM25 (`k1=0.9`, `b=0.4`, depth 1,000).
- DCG: original 0.072795, clean 0.128524, keywords 0.216977, salient sentences 0.082214, per-query oracle 0.239521. The original reproduced the prior BM25 baseline exactly. Full metrics and 500 per-query rows are in `results/variants/`; four TREC runs are saved locally and excluded from Git.
- Keywords improved DCG over original for 281 queries and worsened it for 26. Its aggregate gain was 0.144182 DCG, closing 86.5% of the 0.166726 original-to-oracle gap. The oracle exceeds keywords by only 0.022544 DCG; QPP selection must beat keywords to add value beyond a fixed rewrite.
- Paired Wilcoxon for keywords versus original per-query DCG: statistic 1692.5, two-sided uncorrected p = 3.84e-45. This supports an improvement on this dev set; it does not imply that the rule transfers to human-authored ToT queries.

## 2026-11-30 — First unsupervised QPP selection (RQ2)
- Local score-only predictors from the four saved rule-variant TREC runs were evaluated independently on 500 dev queries. NQC as top-100 score standard deviation selected DCG 0.0876; our mean-normalized version selected 0.1924; normalized top-1-to-top-10 gap selected 0.1679. Raw top score and top-ten mean both chose the long original for every query (DCG 0.0728). All are below the fixed keywords rule (0.2170).
- This is an exploratory negative result for these predefined score-only predictors, not a claim about all QPP methods. The methods require retrieval scores and have different inference cost from pre-retrieval predictors. Exact formulas, tie handling, and the evaluation protocol are in `docs/qpp_methods.md`.
- Prepared `07_pre_qpp_selection.ipynb` for IDF, ICTF, SCQ, and SCS using the private Lucene index. It has not run yet. Predictor choice and supervised fitting must not be tuned on the dev labels used here.
- Added `06_score_qpp_selection.ipynb` as a local notebook entry point for the already completed score-only experiment. It runs the same versioned Python implementation and uses the four saved Notebook 04 `.run` files; no Kaggle run is needed for Step 06.

## 2026-11-30 — Pre-retrieval QPP on rule variants (RQ2)

- Kaggle notebook `tot-07-pre-qpp-selection` completed in about 100 seconds (user report). Its exported code exactly matches the prepared notebook; all five code cells executed with no notebook error outputs. Inputs were the private BM25 index, Notebook 03 dev variants, and Notebook 04 per-query relevance outcomes. Index statistics: 6,407,814 documents, 2,256,161,037 total terms.
- Saved the executed notebook as `notebooks/07_pre_qpp_selection.ipynb` and all three output files under `results/variants/`. Validation found 2,000 unique query-variant feature rows, 3,000 unique query-method selections, and 500 queries. Each selection matches the predictor argmax, its recorded feature value and relevance outcome, and the recomputed aggregate DCG.

| Selector | Dev DCG | Choices different from fixed keywords |
|---|---:|---:|
| Original | 0.072795 | — |
| Fixed keywords | 0.216977 | — |
| Oracle | 0.239521 | — |
| IDF average | 0.215606 | 8 |
| IDF maximum | 0.072795 | 500 |
| IDF sum | 0.072795 | 500 |
| ICTF average | 0.215372 | 5 |
| SCQ average | 0.216915 | 3 |
| SCS full | 0.195456 | 61 |

- The best of these six pre-retrieval selectors, SCQ average, is 0.000062 DCG below fixed keywords. It chose keywords for 497/500 queries. Its three changes included one gain, one loss, and one tie; the net difference was negative. IDF maximum and sum always selected the original long query, consistent with length/rare-term preference in these formulas. This result is limited to the six specified predictors and the current four rule variants. Selecting SCQ as a tuned method from dev would overstate generalization; show all methods, and evaluate any later model on separate data.

## 2026-11-30 — Prepared CPU training retrieval while GPU pilot waits

- User reports Notebook 05 is still queued for a Kaggle GPU. Prepared `08_train_rule_retrieval.ipynb` independently for Kaggle CPU. It attaches the existing index and Notebook 03 train variants, processes numeric qids in 500-query batches, and uses train qrels only. `BATCH_ID = 0` is the first run; later batches 1–7 cover all 4,000 train queries without changing the candidate set.
- The notebook uses the same BM25 settings and depth as Notebook 04. For each of 2,000 variants in a batch, it saves the relevant rank, six retrieval metrics, and five top-100 score features in a compact JSONL file. A manifest records the batch/qid hash, settings, aggregate metrics, and any fallback searches. It does not write large TREC run files. Batch 0 has not run yet. Expect a retrieval workload closer to Notebook 04 than to the 100-second Notebook 07 term-statistics run; actual time depends on Kaggle CPU conditions.

## 2026-12-01 — LLM dev variant generation completed (RQ1)

- `tot-05-llm-variants-dev` completed on a Tesla T4. The generated 500 keyword and 500 description rewrites took 37.7 minutes after model loading, faster than our earlier estimate. The exported four code cells match the prepared notebook and have no error outputs. The model was `Qwen/Qwen2.5-3B-Instruct` at revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, deterministic decoding, 96 new-token maximum. The raw JSONL is saved locally in ignored `data/variants/`; the manifest and quality report are tracked under `results/variants/`.
- All 1,000 rewrites are nonempty and distinct, with exactly two types for each of 500 dev qids. Mean whitespace lengths are 14.5 words for keywords and 30.8 for descriptions, versus 216.5 words for originals. The prompt's 35/50-word limits were exceeded by 7 keyword and 9 description outputs.
- Quality issue: 148/500 keyword rewrites are one whitespace token, commonly a long hyphenated or underscored string; 50 contain underscores and 247 contain hyphens. Four keyword rewrites repeat a token at least five times. Notebook 05 also logged an attention-mask warning because padding and end-of-sequence IDs coincide; the output exists, but the warning should be addressed if generation is rerun. These observations use no qrels.
- Prepared `09_llm_variant_eval.ipynb` for Kaggle CPU. It evaluates three candidates: raw keywords, a deterministic lexical normalization (split underscores/dashes, deduplicate tokens, cap at 35), and raw descriptions. The raw output is preserved. Local validation found normalization changes 369/500 keyword strings and leaves no single-token normalized keyword queries. Retrieval will determine whether the normalization improves BM25; do not assume it does based on formatting alone.
- At this point the user also reported Notebook 08 batch 0 complete; its outputs were subsequently received and checked below.

## 2026-12-01 — First supervised train-label batch completed (RQ3)

- Received the exported `tot-08-train-rule-batch-00` notebook and both outputs. Its six code cells exactly match the prepared source, executed without notebook error outputs, and used the private index, Notebook 03 train variants, and train qrels. It covered numeric train qids `0001`–`0500`, exactly 500 positive qrels, with BM25 `k1=0.9`, `b=0.4`, depth 1,000 and no fallback searches.
- Saved 2,000 unique query-variant rows and manifest under `results/train/`. Validation matched the local train-variant qid list and manifest SHA-256, confirmed all four variants per qid, finite score features, all relevant-rank metrics, and every recomputed aggregate and oracle DCG. Each search returned 1,000 hits.

| Train batch 0 variant | DCG | RR | S@10 | S@100 |
|---|---:|---:|---:|---:|
| Original | 0.108254 | 0.045933 | 0.096 | 0.230 |
| Clean | 0.171225 | 0.098753 | 0.146 | 0.324 |
| Keywords | 0.289025 | 0.205379 | 0.308 | 0.488 |
| Salient sentences | 0.125723 | 0.063818 | 0.114 | 0.274 |
| Per-query oracle | 0.320784 | 0.232360 | 0.342 | 0.528 |

- Keywords improved over the original on 316 train queries, worsened on 42, and tied on 142. The train-batch oracle exceeds fixed keywords by 0.031758 DCG. These are training-set results, not a held-out estimate; compare models on the 500 dev queries only after fitting on train. One batch is sufficient to start a pilot selector, with seven further 500-query batches available if needed.
- The executed Notebook 08 timestamps show about 1 hour 48 minutes from first to last cell. Seven more similar batches would require roughly 12–14 hours of CPU execution before setup or queue time; first assess whether the pilot benefits from more labels.

## 2026-12-01 — Local supervised selector pilot (RQ3)

- Used the 500 train qids from batch 0 and four rule variants per qid. Features available without qrels at decision time were variant type, five top-100 BM25 score features, and variant word counts. Model choice used five-fold `GroupKFold` by train qid, comparing a ridge regressor (alpha 10) with a shallow random forest (200 trees, depth 5, minimum leaf 10). Neither model saw dev labels during fitting or selection. The implementation and a local notebook entry point are in `notebooks/`.
- Train cross-validated DCG: ridge 0.273837; forest 0.269751; fixed keywords 0.289025. Ridge was chosen using train folds, refit on all 500 train qids, and evaluated on dev once. Dev DCG: selected 0.198719, fixed keywords 0.216977, original 0.072795, oracle 0.239521. It switched from keywords for 115/500 queries, gaining DCG on 14, losing on 47, and tying on 439; aggregate loss versus fixed keywords was 0.018258 DCG.
- This is an exploratory score-and-type supervised pilot, not the planned final LightGBM ranker. The result reinforces that current rule candidates have little useful selection headroom; Notebook 09 will test whether LLM variants expand the candidate set. More train batches and pre-retrieval features can then be considered without selecting methods on dev.

## 2026-12-01 — LLM dev retrieval completed (RQ1 and RQ3 setup)

- `tot-09-llm-variant-eval` completed without notebook errors. Its source exactly matches the prepared notebook; all 1,500 query-variant outcomes, metrics, and normalized variant texts were saved. It used the same 6,407,814-document index, BM25 settings, and 1,000-deep retrieval as Notebook 04, with zero fallback searches. The retrieval cell took about 9 hours 50 minutes according to execution timestamps. Our earlier 1–2 hour estimate was too low; future CPU planning must use the observed runtime and allow for Kaggle variation.
- Recomputed every fixed variant metric, the LLM-only oracle, all ranks/score features, and a combined rule/LLM oracle using `scripts/analyze_llm_rule.py`. Raw LLM keywords reached dev DCG 0.256065, normalized LLM keywords 0.275316, and LLM descriptions 0.288223. Each exceeds the rule-keyword baseline 0.216977. Description versus rule keywords gained 0.071245 mean DCG, improving 254 queries, worsening 121, and tying 125; paired query bootstrap 95% interval [0.0473, 0.0952] (10,000 resamples, seed 42). These are dev-set comparisons, not hidden-test claims.
- Raw LLM keyword queries returned zero documents for 31/500 qids; all 31 were a single underscored token with no spaces. Normalization returned 1,000 documents for each of the 500. Of the 31 zero-hit raw queries, normalization found the relevant page in the top 1,000 for 20. Across all 500 qids, normalization gained 0.019251 mean DCG over raw keywords (68 better, 36 worse, 396 tied; paired bootstrap interval [0.0106, 0.0292]). This supports retaining both raw and normalized outputs in the record and using the normalized form for the next train pilot.
- The oracle across all seven rule/LLM candidates is DCG 0.396362. A focused candidate set of rule keywords, normalized LLM keywords, and LLM descriptions retains DCG 0.389094 oracle (chosen counts 198/154/148), leaving 0.100872 above the fixed LLM description. The raw LLM keywords and other rule variants add only 0.007267 oracle DCG beyond this focused set. This is an upper bound using dev qrels, not an achievable selector result.
- Prepared `11_llm_variants_train_batch.ipynb` for the same train qids 0001–0500 as Notebook 08. It pins Notebook 05's model revision and generation recipe. The output will allow a targeted supervised selector after CPU retrieval of its normalized keywords and descriptions. No qrels are read in generation.
- Prepared `12_train_llm_retrieval.ipynb` while GPU generation is pending. It reuses Notebook 09's label-free normalization, asserts the Notebook 08 batch-0 qid hash, and retrieves only normalized LLM keywords plus LLM descriptions (1,000 train searches). It saves compact labels, top-100 score features, and a manifest. This CPU run depends on Notebook 11's output; do not start it before that output exists. Based on Notebook 09's 9h50m for 1,500 dev searches, reserve several hours for this run; no exact time is guaranteed.
- Independently evaluated the five previously defined score-only QPP predictors on the targeted three-candidate dev set using saved retrieval scores. DCG: raw top-100 score standard deviation 0.2478, mean-normalized standard deviation 0.2849, top score 0.2302, top-ten mean 0.2272, normalized rank-one-to-ten gap 0.2827. None beats fixed LLM description 0.2882; targeted oracle is 0.3891. No model was trained or chosen on dev. Code and all per-query selections are saved under `scripts/targeted_score_qpp.py` and `results/variants/`.

## 2026-12-01 — LLM train batch 0 generated (RQ3 setup)

- Notebook 11 produced 1,000 rewrites for train qids `0001`–`0500` in 40.67 minutes after model loading. The source-only exported notebook matches the prepared code but contains no execution outputs; completion is evidenced by the output JSONL and manifest. The manifest's qid SHA-256 matches Notebook 08 batch 0, and model ID, pinned revision, prompt version, and decoding settings match the dev generation manifest. The raw JSONL is saved locally in ignored `data/variants/`; manifest and quality summary are tracked under `results/train/`.
- All 1,000 texts are distinct and nonempty. Keyword outputs: 136/500 are one whitespace token, 47 contain underscores, 260 contain hyphens, and 9 exceed the 35-whitespace-word prompt limit. Seven descriptions exceed 50 whitespace words. Notebook 12's exact normalization changes 367/500 keyword strings and leaves none as a single whitespace token. These are format checks only, not train retrieval outcomes.
- Notebook 12 can now be run on Kaggle CPU with the index dataset and Notebook 11 output. It will retrieve 500 normalized keyword and 500 description train variants, producing the missing train-only labels and score features for the targeted selector.
- While Notebook 12 runs, prepared `14_targeted_supervised_selector.ipynb` and its local Python implementation. It combines Notebook 08 rule-keyword train rows with Notebook 12's two LLM train rows on exactly the same 500 qids. Features are variant type, five top-100 BM25 score features, word counts, and within-query centered versions. Five-fold train-qid CV compares fixed description with ridge, shallow random forest, and histogram gradient boosting; the selected strategy is fixed before dev labels are loaded. No Notebook 14 result exists yet.

## 2026-12-01 — Notebook 12 cancellation and checkpoint revision

- The user reported that committed Notebook 12 version 1 was accidentally canceled after 11,176.6 seconds (3h06m16s). Kaggle showed 250.9 kB of output; the pre-retrieval normalized-variants file is exactly 250,895 bytes, matching that display. The original notebook accumulated retrieval rows in memory and wrote its per-variant JSONL only after all 1,000 searches, so no completed search work from this canceled version can be resumed.
- Updated Notebook 12 to flush and sync each completed 16-query batch into `train-llm-batch-00-pervariant.jsonl`. A later run can attach a previous version's output as an additional Input, validate the source-file SHA-256 and qid/variant keys, and skip recovered rows. A local recovery check also handled a truncated final checkpoint line. The update changes storage and recovery only: the index, BM25 `k1=0.9`, `b=0.4`, depth 1,000, 500 qids, and both LLM variants remain the same. Java Lucene BM25 runs on CPU; selecting a Kaggle GPU does not accelerate this code path.

## 2026-12-01 — Train LLM retrieval and targeted supervised selection (RQ3)

- The checkpointed Notebook 12 completed on Kaggle CPU in 11,325.6 seconds (3h08m46s). Its six code cells executed, with no notebook exception. The complete export replaced the source-only local notebook. The zip supplied a manifest, 1,000 per-variant retrieval outcomes, and 1,000 normalized evaluation texts. The manifest reports `recovered_rows=0`, zero fallbacks, the 6,407,814-document index, BM25 `k1=0.9`, `b=0.4`, and depth 1,000.
- Validated archive integrity; exact source-file SHA-256; the same 500 qids and qid hash as Notebook 08; one normalized-keyword and one description row per qid; nonempty evaluation texts; rank, DCG, RR, and success-cutoff formulas; finite score features; recomputed aggregate metrics; and exact match between executed and prepared notebook code cells. The run inputs were the private index Dataset and Notebook 11 output; no new qrels were used in variant generation. The evaluation texts are stored in ignored `data/variants/`; the compact outcomes and manifest are tracked in `results/train/`.
- Train DCG: normalized LLM keywords 0.348151, LLM description 0.394048, and two-variant oracle 0.464795. These train figures are higher than their dev counterparts; they are different query sets, so the gap is not a model improvement measurement.
- Ran local Notebook 14 implementation on the aligned 500 train qids. Five-fold `GroupKFold` by qid selected ridge (`alpha=10`) from three predefined regressors and a fixed-description baseline: out-of-fold train DCG was ridge 0.406510, forest 0.403960, histogram gradient boosting 0.395055, fixed description 0.394048. The selected ridge model was refit on all 500 train qids before dev evaluation. No dev labels entered its fitting or model selection.
- On 500 dev qids, ridge reached DCG 0.300824 and RR 0.214733 versus fixed LLM description DCG 0.288223 and RR 0.192573. The targeted three-variant oracle is DCG 0.389094. The ridge gain is 0.012602 DCG, closing about 12.5% of the fixed-description-to-oracle gap. It selected description for 281 qids, normalized LLM keywords for 157, and rule keywords for 62. Compared with fixed description: 77 DCG gains, 77 losses, 346 ties.
- Paired bootstrap over dev qids (10,000 resamples, NumPy seed 42) gives a 95% percentile interval of [-0.0044, 0.0301] for ridge minus fixed-description mean DCG. The interval crosses zero; treat the gain as preliminary. S@1 improved 0.136 to 0.164 and S@10 remained 0.308, while S@100 fell 0.556 to 0.536 and S@1000 fell 0.764 to 0.740. The cutoff tradeoff and 77 losses require error analysis before a final claim.

## 2026-12-01 — Preserved the fitted supervised model

- The first Notebook 14 run saved hyperparameters, metrics, and per-query predictions, but did not preserve the fitted ridge coefficients. Updated its local implementation to export `results/models/targeted-ridge-weights.json` after train-only model selection and fitting, before loading dev outcomes. The 2.6 kB JSON records 17 ordered feature names, `StandardScaler` means and scales, ridge coefficients and intercept, alpha 10, scikit-learn version, train qid hash, and SHA-256 hashes of both train-outcome files. The root `models/` cache remains ignored; this small, readable result artifact is tracked.
- Independently reconstructed all 1,500 dev predictions from the JSON and saved dev feature sources: maximum absolute difference from Notebook 14 predictions was 2.22e-16, with zero selected-variant mismatches across 500 qids. Thus the stored weights reproduce the observed selector, while the saved script and train rows permit retraining.

## 2026-12-01 — Nested train-only validation (RQ3)

- Added local Notebook 15 and `notebooks/py_sources/15_nested_cv_validation.py`. Its five outer `GroupKFold` splits each hold out 100 complete train qids. Within each 400-qid outer training split, four inner grouped folds compare fixed LLM description with the three predefined regressors from the shared `src/totqpp/selection.py` definitions. Inner mean DCG chooses the strategy, with fixed description winning a tie; a chosen model is refit only on outer-training qids before predicting the outer holdout. The script reads no dev outcomes.
- Refactored Notebook 14 to use the same shared feature and model definitions. Rerunning it produced byte-identical metrics, per-query selections, and fitted ridge weights, confirming the refactor did not change the earlier experiment.
- Nested out-of-fold DCG was 0.398961 versus fixed LLM description 0.394048 on these 500 train qids; the three-candidate train oracle was 0.506370. The nested selector improved 85 qids, harmed 91, and tied 324. Paired 10,000-resample bootstrap (seed 42) for the mean DCG gain of 0.004913 gave a percentile 95% interval of [-0.0136, 0.0235]. This interval conditions on the five fitted outer models and does not include model-training variability on new datasets.
- The inner procedure selected ridge in two outer folds and forest in three. Across the 500 outer test decisions it chose description 263 times, normalized LLM keywords 159 times, and rule keywords 78 times. Nested S@1 was 0.250 versus fixed 0.234; S@100 fell 0.654 to 0.618 and S@1000 fell 0.858 to 0.844. Each of the 500 qids appears in exactly one outer test fold; all per-query choices, outcomes, and aggregates were independently checked against the saved train rows. Exact fold details and selections are in `results/train/nested-cv-batch-00-*`.
- This analysis strengthens the conclusion that a small selection gain is possible but unconfirmed. It does not create an independent external test; the five outer folds reuse the existing 500 training qids. The next research decision is whether a new held-out retrieval batch is worth the compute, then finalize the report with the existing uncertainty and negative QPP findings.

## 2026-12-01 — Prepared one independent held-out batch

- The user authorized one additional day of experiments before the report. We chose the untouched train qids 0501–1000 as a held-out batch. The previously selected ridge weights in `results/models/targeted-ridge-weights.json` remain frozen; no labels or metrics from this batch may be used to fit or change it before its first evaluation.
- Prepared Notebook 16 for Kaggle GPU. It copies Notebook 11's pinned Qwen2.5-3B-Instruct revision, prompts, decoding, input order, and 500-query size, changing only the batch to qids 0501–1000 and output names to batch 01. The expected qid SHA-256 is `f741918543427d38e146b07c402f30cadba7ad62a52667e592bbdb2e6fcf8451`. No qrels are read in generation.
- Next prepare a CPU notebook that retrieves only rule keywords, normalized LLM keywords, and LLM descriptions for those qids, with checkpointed 16-query chunks. This avoids spending time on the other three rule variants. After downloading its outputs, apply the frozen model locally and compare with the fixed-description baseline. A new held-out result tests generalization; it does not automatically improve the model.
- Prepared Notebook 17 for Kaggle CPU with three inputs: the private index Dataset, Notebook 03 rule-variant output, and Notebook 16 LLM output. It validates the batch-01 qid hash and both source-file hashes, uses the same BM25 settings, normalization, rank metrics, and score features as the earlier runs, and saves completed 16-query chunks for recovery. Only 1,500 targeted searches are scheduled; the original, clean, and salient-sentence rule variants are omitted.
- Prepared local Notebook 18 to load the already committed ridge coefficients, reproduce the exact 17-feature order, and score all 500 new qids without fitting or choosing a model on their labels. It verifies source hashes and per-variant aggregate metrics before reporting the frozen selector, fixed description, oracle, paired differences, and 10,000-resample uncertainty. These notebooks are prepared only; no held-out result exists yet.
- Explored a conservative rule that switches away from LLM description only when the ridge-predicted alternative exceeds it by a margin. The train-only pilot in `scripts/assess_switch_margin.py` screened nine margins and nested margin choice inside four inner folds for each of five outer qid folds. Its nested DCG was 0.400580 versus fixed description 0.394048 and the previous unrestricted procedure's nested 0.398961; the paired interval for its 0.006531 gain over fixed was [-0.0077, 0.0208]. Selected margins varied across outer folds (0, 0.02, 0.03, 0.08), and S@100 remained below fixed (0.624 versus 0.654). This small, uncertain pilot did not justify replacing the already frozen ridge for the primary independent evaluation. No batch-01 labels were used.
- While reviewing further improvements, we updated the not-yet-run Notebook 17 to save all top-1,000 ranked page IDs alongside the compact outcome checkpoint. Both files recover together after interruption. This adds no search queries and permits a fixed reciprocal-rank-fusion analysis later; the large ranked-list file should stay outside Git. The primary frozen-selector protocol and BM25 settings are unchanged.
- Reviewed measured bottlenecks and external model/paper evidence in `docs/IMPROVEMENT_ROADMAP.md`. On dev, the fixed LLM description missed the target at depth 1,000 for 118 qids; the other two targeted candidates recovered 41, while all three missed 77. This separates headroom from choosing among existing results versus finding better candidates. We predeclared equal-weight RRF with `k=60` as a secondary analysis after the frozen selector test, and a 50–100-query train-side 7B pilot as optional work. No 7B or RRF result is claimed. The user reports Notebook 16 is running; its output has not been reviewed.

## 2026-12-01 — Held-out LLM generation completed

- Ingested `results (10).zip` and the executed `tot-16-heldout-llm-variants.ipynb`. Archive integrity passed; all four code cells executed with no notebook exception and exactly match the prepared Notebook 16. The manifest confirms the pinned Qwen2.5-3B revision, prompt version, decoding, 500 qids 0501–1000, expected qid hash, and 40.2-minute generation time. Each qid has exactly one keyword and one description rewrite; all 1,000 texts are distinct and nonempty.
- Saved raw rewrites locally under ignored `data/variants/`, manifest and quality/hash record under `results/train/`, and the executed notebook under `notebooks/`. Format checks found 179 keyword outputs with one whitespace token, 73 with underscores, 251 with hyphens, 8 above 35 whitespace words, and 9 descriptions above 50 words. These are formatting observations, not a hallucination assessment. Notebook 17 will apply the previously fixed keyword normalization.
- Next run Notebook 17 on Kaggle CPU with the private index, Notebook 03 output, and Notebook 16 output. It performs 1,500 searches, saves paired outcome/ranking checkpoints, and supplies inputs for the frozen Notebook 18 evaluation. No new retrieval score is available from generation alone.
- The user clarified that the earlier one-day estimate is not a deadline or a reason to drop potentially useful improvements. Keep the controlled experimental order and pursue promising changes based on evidence, with time estimates used for planning.

## 2026-12-01 — Parallel dev analysis during Notebook 17

- User reports Notebook 17 is running. Ran the new local `scripts/audit_dev_headroom.py` using existing dev outputs only. Preferring fixed description on oracle ties preserves oracle DCG 0.389094 and assigns description 280, normalized LLM keywords 131, and rule keywords 89 choices. Exactly 220 qids offer strict improvement over description; 102 tie across all three candidates.
- Joint paired bootstrap of selector gain and oracle gap (10,000 query resamples, seed 42) estimates a captured-gap fraction of 12.49%, with 95% percentile interval [-4.85%, 27.22%]. This correct ratio calculation retains dependence between numerator and denominator; it still does not establish a selection gain. Saved source hash and all diagnostics in `results/variants/dev-headroom-audit.json`.
- Prepared a reproducible uniform 25-query sample from the 77 common misses, with original queries and variant texts in ignored `data/analysis/`. Manual tags and target-page inspection are pending. No held-out retrieval outcomes were used or changed.

## 2026-12-01 — Prepared an executable parallel GPU experiment

- User prefers runnable experiments to manual review. Prepared Notebook 19 (`tot-19-model-size-pilot`) for generation on a fixed uniform sample of 100 training qids from 0001–0500, seed 42, excluding the running held-out test. It generates the existing description prompt under 3B FP16, 3B INT8 and 7B INT8 (300 outputs). This provides a precision check alongside a same-precision model-size comparison; no retrieval gain is assumed.
- Pinned both model revisions; matched the existing system/description prompts and greedy 96-token decoding; recorded source/config hashes and runtime package versions; added per-description flushed/synced recovery. Verified sample membership/hash, exact prompt equality, source and cell compilation, and recovery from a truncated last line. GPU loading and generation remain untested locally and require Kaggle.
- Run instructions and the later paired CPU retrieval protocol are in `docs/MODEL_SIZE_PILOT.md`. Notebook 17 and the primary frozen-selector evaluation remain independent of this exploratory pilot.

## 2026-12-02 — Model-size generation completed; retrieval prepared

- Ingested `results (11).zip` and executed `tot-19-model-size-pilot.ipynb`. All four code cells match prepared code and executed without notebook errors. Archive integrity, config/variants hashes, pinned revisions and prompts, the 100-qid seed-42 sample from train 0001–0500, all 300 unique qid/condition rows, manifest counts and output quality counters passed. Saved raw text locally, executed notebook, config, manifest and validation/hash report.
- Generation loop including model loads took 29.35 minutes on Tesla T4. No output reached the 96-token cap. Word-limit exceedances were 1 FP16-3B, 4 INT8-3B and 0 INT8-7B. All 100 FP16 descriptions reproduce Notebook 11 exactly; only 2 INT8-3B descriptions equal the corresponding FP16 text. These observations do not establish a retrieval-quality effect or a hallucination rate.
- Prepared Notebook 20 CPU retrieval with the same BM25 and depth, using only the private index and Notebook 19 output. It deduplicates exact same-qid/same-text descriptions (298 searches for 300 rows), saves full docid/outcome checkpoints every 16 queries, performs no trimming, and reports three predefined paired comparisons for DCG, RR and S@k with 10,000-query-bootstrap intervals. Confirmed synthetic input validation, deduplication, metrics and complete recovery; Lucene execution remains pending on Kaggle. No held-out batch-01 results were consumed.

## 2026-12-02 — Model-size retrieval completed

- Ingested `results (12).zip` and executed Notebook 20. Archive integrity, exact prepared/executed code equality, four executed code cells with no errors, 300 unique condition rows, expected source/config/qid hashes, index/BM25 parameters, rank/metric formulas, duplicate-free ranked lists and aggregate metrics passed. Recomputed all 18 metric differences, win/loss/tie counts and paired bootstrap intervals. No fallback searches or recovered rows. All 100 FP16 baseline ranks exactly reproduce Notebook 12. Target IDs agree across conditions for all 95 qids with any hit; full qrels are not stored locally, so we cannot independently rejudge the 5 common misses.
- Pilot train DCG: 3B FP16 0.396398, 3B INT8 0.409196, 7B INT8 0.419359. Primary same-precision gain is +0.010163, paired 95% interval [-0.05590, 0.07602], 42 gains/33 losses/25 ties. Practical 7B INT8 versus existing 3B FP16 gain is +0.022961, interval [-0.03758, 0.08226], 48/33/19. Both include zero. S@1000 is 0.89/0.84/0.87 respectively; 7B recovers 6 FP16 misses and loses 8 FP16 hits. These findings do not establish that 7B is a better replacement or that quantization is harmless.
- Saved compact per-variant outcomes, metrics and validation/hash records in `results/train/`, full ranked rows in ignored `runs/model-size-pilot/`, and the executed notebook. Keep 3B FP16 for the frozen test, complete the Notebook 17/18 chain and specified RRF check; any later model upgrade requires a larger independent comparison. No held-out batch-01 data were used for this pilot.
