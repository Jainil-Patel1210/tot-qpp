# Model-size pilot — Notebook 19

Prepared 1 December 2026. This GPU experiment can run alongside Notebook 17's CPU retrieval. It uses no qrels and no held-out batch-01 queries. It does not change the frozen selector test.

## Generation result — 2 December 2026

Notebook 19 completed all three conditions on Tesla T4 in 29.35 minutes (reported generation loop including model loads; installation excluded). Archive integrity, 300 unique qid/condition keys, nonempty outputs, config/data hashes, expected sample, pinned revisions, executed code equality, and all four executed code cells passed validation. No notebook errors, output token-cap hits, or recovered rows occurred.

All 100 3B FP16 descriptions exactly reproduce Notebook 11's corresponding descriptions. The 3B INT8 descriptions match FP16 on only 2/100 qids, and 7B INT8 matches 3B INT8 on none. Text changes alone imply neither retrieval gain nor loss. Word-limit exceedances: 3B FP16 1, 3B INT8 4, 7B INT8 0. Raw texts are saved in ignored `data/variants/`; config, manifest and validation record are in `results/train/`.

## Next execution — Notebook 20 (CPU)

1. Import `notebooks/20_model_size_retrieval.ipynb` and name it `tot-20-model-size-retrieval`.
2. Attach two inputs: private Dataset `jainilpatel12/tot-en-bm25-index` and the completed Notebook 19 output. The latter must contain its variants JSONL, config JSON and manifest JSON.
3. Select CPU / Accelerator None, enable Internet, then Save Version → Save & Run All. It can run independently of Notebook 17 if Kaggle permits another concurrent CPU run.
4. Preparation should report 100 qids, 300 condition rows and 298 unique qid/text searches. Exact duplicate descriptions for the same qid reuse their result; descriptions are not trimmed or normalized. BM25 remains `k1=0.9`, `b=0.4`, depth 1,000. Progress/checkpoints appear every 16 queries per condition.
5. Download the entire output ZIP and executed notebook. Required outputs: `model-size-pilot-retrieval-pervariant.jsonl` (300 outcomes with full docid lists) and `model-size-pilot-retrieval-metrics.json` (paired metrics and uncertainty).

For interruption recovery, attach the previous version's output as another Input to the unchanged notebook. Checkpoint rows validate the retrieval config/source/qrels hashes and their ranked target positions. Local synthetic verification passed for 298 searches producing 300 outcomes, metric aggregation, and complete recovery without repeated searches. Actual Lucene retrieval awaits Kaggle execution.

## Run on Kaggle

1. Import the latest `notebooks/19_model_size_pilot.ipynb`.
2. Rename it `tot-19-model-size-pilot`.
3. Attach only the private Dataset `jainilpatel12/tot-en-bm25-index`, which supplies `queries-train-en.jsonl`. Do not attach Notebook 16 or 17 outputs.
4. Enable Internet and select GPU T4 (T4 x2 is fine; the notebook uses GPU 0, loading models sequentially).
5. Choose Save Version → Save & Run All. The first cell should print 100 train queries and 300 descriptions. Downloads/loading appear before generation; generation reports the first item then every ten items per condition.
6. Download the entire output archive and executed notebook. Required outputs: `variants-model-size-pilot-train-en.jsonl` (300 rows), `model-size-pilot-config.json`, and `model-size-pilot-manifest.json`.

Each completed description is flushed and synced. For an interrupted run, attach the previous version's complete output as an extra Input and run the unchanged notebook. Source/config hashes and keys are validated before recovery.

## Comparison fixed before generation

Uniform random sample of 100 train qids from 0001–0500, Python seed 42, sorted by numeric qid. Expected qid hash: `fa669c0493e80a1b16bb26f83d500b27a588953ec8feb4b335af516c1fa154f6`. This sample is for exploratory model comparison; it is not an independent evaluation of the selector trained on these qids.

| Condition | Model revision | Purpose |
|---|---|---|
| Qwen2.5-3B-Instruct FP16 | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Match the existing baseline recipe |
| Qwen2.5-3B-Instruct INT8 | Same 3B revision | Measure precision sensitivity |
| Qwen2.5-7B-Instruct INT8 | `a09a35458c702b33eeacc393d103063234e8bc28` | Compare model size under the same loading precision |

All three use the existing description prompt, the same system prompt, greedy decoding and a 96-token output cap. No keyword prompt change, trimming, or additional sampling is introduced. Token-cap and word-limit observations are recorded, not repaired selectively. Model size here also bundles architectural/training differences; it is not a causal parameter-count-only experiment.

Both INT8 runs use the documented [BitsAndBytesConfig loading interface](https://huggingface.co/docs/transformers/quantization/bitsandbytes); the [official 7B metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct) supplied its revision. INT8 reduces memory requirements and may alter outputs, which is why the 3B precision control is included. No claim of identical FP16/INT8 quality is assumed.

## Evaluation after generation

### Completed pilot retrieval — 2 December 2026

Notebook 20 completed without notebook errors or fallback searches. Validated all 300 rows, source/config hashes, sample membership, unique ranked IDs, rank-to-metric formulas, aggregate metrics and all 18 paired metric comparisons including their 10,000-resample intervals. All 100 FP16 ranks reproduce Notebook 12. Full qrels are not available locally; target IDs are mutually consistent across the retrieved lists for the 95 qids where at least one condition found the target. Full ranked rows are stored locally in ignored `runs/model-size-pilot/`; compact outcomes, metrics and validation/hash record are tracked in `results/train/`.

| Condition | DCG | RR | S@1 | S@10 | S@100 | S@1000 |
|---|---:|---:|---:|---:|---:|---:|
| 3B FP16 (existing baseline) | 0.3964 | 0.2986 | 0.23 | 0.44 | 0.68 | 0.89 |
| 3B INT8 | 0.4092 | 0.3235 | 0.26 | 0.41 | 0.66 | 0.84 |
| 7B INT8 | 0.4194 | 0.3245 | 0.26 | 0.46 | 0.70 | 0.87 |

| Paired DCG comparison | Mean difference | 95% bootstrap interval | Gains / losses / ties |
|---|---:|---|---|
| Primary: 7B INT8 minus 3B INT8 | +0.01016 | [-0.05590, 0.07602] | 42 / 33 / 25 |
| Practical: 7B INT8 minus 3B FP16 | +0.02296 | [-0.03758, 0.08226] | 48 / 33 / 19 |
| Precision: 3B INT8 minus 3B FP16 | +0.01280 | [-0.03888, 0.06550] | 38 / 34 / 28 |

The 7B condition has the highest observed mean DCG, but all three DCG-difference intervals include zero. This is an inconclusive 100-query training pilot, not a demonstrated model-size gain or a general equivalence result. The current FP16 baseline found 89 targets in the top 1,000 versus 87 for 7B INT8: 7B recovered 6 baseline misses and lost 8 baseline hits. Their union contains 95 targets, showing complementarity without proving that a deployable fusion/reranker can exploit it. Do not compare this table's training sample directly to the 500-query dev DCG of 0.2882.

Retain the current 3B FP16 pipeline for the frozen evaluation. Prioritize Notebook 17 → frozen Notebook 18 and the already specified fixed RRF comparison. If larger-model work continues, freeze the 7B recipe and evaluate a larger independent training-validation sample with both DCG and success cutoffs before adopting it. Reusing these same 100 labels to choose a new prompt would make its next result exploratory on this sample.

### Predeclared protocol (retained for provenance)

Validate the 300 outputs and run a separate CPU retrieval evaluation under the existing BM25 settings (`k1=0.9`, `b=0.4`, depth 1,000). Primary pilot comparison: 7B INT8 versus 3B INT8. Report 7B INT8 versus 3B FP16 as the practical upgrade comparison, and 3B INT8 versus FP16 as the precision check. Compare paired DCG, RR and S@k, confidence intervals, win/loss/tie counts and output-fidelity observations. These are 100-query pilot results; a promising change needs confirmation on untouched queries. Do not feed these new variants into the old ridge and claim it remains validated.

At preparation, local checks passed for Python/cell compilation, prompt equality with Notebook 16, fixed sample membership, and checkpoint recovery with a truncated final line. GPU loading/generation was subsequently verified by the completed Kaggle run described above.
