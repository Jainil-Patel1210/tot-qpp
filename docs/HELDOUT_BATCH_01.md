# Held-out batch 01 runbook

Purpose: test the ridge selector already fitted on train qids `0001`–`0500` using untouched qids `0501`–`1000`. Keep `results/models/targeted-ridge-weights.json` unchanged until the first held-out result is recorded. This is a test of generalization, not a training run.

**Completed 2 December 2026.** Notebook 17 was validated, Notebook 18 executed locally with frozen weights, and the predeclared RRF comparison completed. See `docs/HELDOUT_BATCH_01_RESULTS.md` for results and interpretation. Steps below are retained for reproducibility; a new run is not required.

## 1. Generate LLM rewrites on Kaggle GPU

Completed and validated on 1 December 2026: 1,000 distinct nonempty rewrites for qids 0501–1000, generation time 40.2 minutes, all four code cells executed without notebook errors. Model revision and code match the prepared recipe. The executed notebook, manifest, and quality checks are saved; continue with Step 2.

1. Import `notebooks/16_heldout_llm_variants.ipynb` as a new Kaggle notebook, preferably named `tot-16-heldout-llm-variants`.
2. Attach the existing private Dataset `jainilpatel12/tot-en-bm25-index`. Select a GPU, enable Internet, then **Save & Run All**.
3. The first cell should print batch `1`, 500 queries, and qids `0501` through `1000`. The final output should include `variants-llm-train-batch-01-en.jsonl` (1,000 rewrites) and `llm-variants-train-batch-01-manifest.json`.
4. Download the completed output archive and executed notebook, and give both to us for validation and saving in the project. The notebook uses the same pinned model and prompts as Notebook 11. No qrels are used for generation.

## 2. Retrieve the three candidates on Kaggle CPU

1. Import `notebooks/17_heldout_targeted_retrieval.ipynb` as `tot-17-heldout-targeted-retrieval`.
2. Attach **three inputs**: the private BM25 index Dataset; the output of `tot-03-rule-variants` containing `variants-train-en.jsonl`; and the completed Notebook 16 output containing `variants-llm-train-batch-01-en.jsonl`.
3. Select CPU, enable Internet, then **Save & Run All**. The preparation cell should print 500 held-out queries and 1,500 candidate searches. Progress appears after the first 16 queries and then every 128 completed queries for each variant. The notebook saves a checkpoint after every 16 queries.
4. If a committed run is canceled, attach that version's **entire** output as an additional Input and rerun the **unchanged** Notebook 17. It validates both source hashes and reuses complete outcome and ranked-document checkpoint rows.
5. On completion, download the entire output archive and executed notebook. The required files are `heldout-targeted-batch-01-pervariant.jsonl` (1,500 rows), `heldout-targeted-batch-01-rankings.jsonl` (ranked page IDs for each variant), `heldout-targeted-batch-01-manifest.json`, and `variants-targeted-batch-01-eval.jsonl`. The ranked lists permit a fixed rank-fusion baseline later without repeating retrieval.

## 3. Apply the frozen model locally

We will validate both Kaggle outputs, save them in the project, and run `notebooks/18_heldout_frozen_selector.ipynb` locally. It uses the ridge coefficients already committed before batch 01 was generated. It compares the frozen selector with always choosing the LLM description, reports the three-candidate oracle as a ceiling, and records paired uncertainty. Do not use held-out labels to tune the model or choose a threshold before this result is recorded.
