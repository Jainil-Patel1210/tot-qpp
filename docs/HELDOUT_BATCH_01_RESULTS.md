# Independent batch-01 results

Recorded 2 December 2026, on 500 previously unused train qids 0501–1000. The ridge weights, Qwen3B prompt and decoding, three candidate types, and BM25 settings were fixed before this batch was evaluated. This is a held-out subset of the public training collection, not an official hidden test set. Absolute scores should not be compared with dev or batch 00 to infer a system change: the queries differ.

## Validation and execution

Notebook 17 completed six code cells with no notebook errors, no recovery, and no fallback searches. The archive supplied all 1,500 outcome rows, normalized evaluation texts, ranked lists, and a manifest. Validated archive integrity, source hashes, exact prepared/executed code equality, qid hash, all three texts/normalization per qid, unique ranked IDs, rank-to-metric formulas, finite score features, and aggregate metrics. The manifest reports exactly 500 positive qrels for 500 queries. Target IDs agree across all lists where observed (383 queries); full qrels are not stored locally, so this cross-check is not an independent relevance rejudgment.

Ran Notebook 18 locally using the committed 17-feature ridge/scaler JSON, with no model fitting or threshold adjustment. Weights hash remains `af7bd886a9cdcdc04e7b75ff37c459358cd5fa2203061d09caba4921afa76dcf`. Recorded the primary result before computing the secondary equal-weight RRF baseline. RRF uses the predeclared `k=60`, three top-1,000 lists, and label-free score/docid tie ordering; no weights or depths were tuned on this batch.

## Retrieval metrics

| System | DCG | RR | S@1 | S@10 | S@100 | S@1000 |
|---|---:|---:|---:|---:|---:|---:|
| Rule keywords | 0.1469 | 0.0801 | 0.044 | 0.148 | 0.298 | 0.510 |
| Normalized LLM keywords | 0.2352 | 0.1591 | 0.112 | 0.246 | 0.422 | 0.638 |
| Fixed LLM description (primary baseline) | 0.2249 | 0.1400 | 0.090 | 0.212 | 0.428 | 0.672 |
| Frozen ridge selector | 0.2398 | 0.1622 | 0.116 | 0.224 | 0.424 | 0.658 |
| Fixed equal-weight RRF (`k=60`) | **0.2638** | **0.1782** | **0.120** | **0.292** | **0.500** | **0.684** |
| Three-candidate selection oracle | 0.3178 | 0.2292 | 0.166 | 0.342 | 0.550 | 0.766 |

The oracle uses relevance labels and is not a deployable system. It bounds choosing a single existing ranking, not arbitrary reranking of the union. Fusion can reorder and combine the lists.

## Paired DCG comparisons

All intervals use 10,000 paired query-bootstrap resamples, seed 42. Secondary intervals are unadjusted for multiple comparisons.

| Comparison | Mean DCG difference | 95% percentile interval | Wins / losses / ties |
|---|---:|---|---|
| **Primary: frozen selector − fixed description** | **+0.01491** | **[+0.00190, +0.02842]** | 75 / 66 / 359 |
| Secondary: RRF − fixed description | +0.03890 | [+0.02177, +0.05628] | 204 / 123 / 173 |
| Secondary: RRF − frozen selector | +0.02399 | [+0.00679, +0.04113] | 195 / 127 / 178 |
| Secondary: RRF − normalized LLM keywords | +0.02864 | [+0.01252, +0.04443] | 200 / 119 / 181 |
| Diagnostic: selector − normalized LLM keywords | +0.00466 | [−0.01209, +0.02177] | 122 / 118 / 260 |

## Interpretation and next decision

The frozen selector's +0.01491 DCG gain over the preregistered fixed-description baseline has an interval above zero on this independent batch. That is stronger evidence than the earlier inconclusive dev comparison. The selector increases S@1 and S@10, but reduces S@1000 by 0.014 (seven targets). This does not establish improvement on every metric or over every fixed type: normalized LLM keywords has higher DCG than description on this batch, and selector versus that fixed type remains uncertain.

Fixed RRF is the strongest measured deployable system on this batch. It improves DCG over the selector by 0.02399 and S@10 from 0.224 to 0.292 (34 additional successes among 500). It uses the same three searches the post-retrieval selector already requires, plus inexpensive local combination. The higher success values are observations; their separate uncertainty intervals are preserved in the JSON output.

Description finds 336 targets in the top 1,000, the selector 329, RRF 342, and the union of candidates 383. Thus 47 description misses are recovered somewhere in the union, 117 queries remain common misses, and fusion's top-1,000 truncation retains fewer targets than the full union. Finding new candidates and moving already retrieved targets upward remain separate improvement opportunities.

The independent-test phase is complete. Preserve these results as a fixed checkpoint. For further work, use RRF as a strong three-search baseline; evaluate any newly chosen method on another unused query set, and keep the historical QPP comparison in the report. A fresh confirmation or bounded reranking experiment can extend the result; there is no need to rerun Notebook 17 or refit the frozen model to reproduce this phase.

## Files

- `results/heldout/heldout-targeted-batch-01-*`: retrieval manifest and compact outcomes.
- `results/heldout/heldout-batch-01-frozen-selector-*`: frozen primary evaluation and per-query predictions.
- `results/heldout/heldout-batch-01-rrf-*`: fixed fusion evaluation and per-query metrics.
- `runs/heldout/`: original and fused ranked lists, saved locally outside Git.
- `scripts/ingest_heldout_batch01.py`, `notebooks/py_sources/18_heldout_frozen_selector.py`, `scripts/evaluate_heldout_rrf.py`: reproducible validation and analysis.
