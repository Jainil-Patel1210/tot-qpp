# Error analysis

## Dev oracle attribution and common-miss review

On 1 December 2026, `scripts/audit_dev_headroom.py` audited the three targeted candidates with description preferred whenever it ties for best. Oracle DCG remains **0.389094**: tie handling changes attribution, not the metric. An alternate strictly improves 220 queries; description is tied for best or better on 280. All three candidates have identical DCG on 102. The oracle chooses description 280 times, normalized LLM keywords 131 times, and rule keywords 89 times under this tie rule.

The supervised selector gains 0.012602 DCG over fixed description, with 77 gains, 77 losses, and 346 ties. It captures 12.49% of the observed oracle gap. A paired bootstrap resampling both the gain and the oracle gap together gives a 95% percentile interval of **[-4.85%, 27.22%]** for that fraction (10,000 resamples, seed 42). This includes zero and is conditional on the fixed candidate pool and fitted selector. It is distinct from dividing the gain interval by a fixed denominator. Exact results are saved in `results/variants/dev-headroom-audit.json`.

The script also reproduced 118 description misses and 77 common misses at depth 1,000, and prepared a fixed-seed uniform sample of 25 common misses in ignored `data/analysis/common-misses-dev-review.md`. Original queries and both LLM rewrites accompany rule keywords for manual review. Tags remain pending; target-page mismatch and false-memory explanations require target-page inspection. No batch-01 outcomes were read.

## Rule-based variants

On the 500-query dev set, the fixed keyword variant improved per-query DCG for 281 queries, harmed 26, and tied 193 compared with the original. It retrieved the relevant page in the top 1,000 for 313 queries versus 144 for the original. The best fixed keywords variant reached DCG 0.2170; an oracle selecting among all four types per query reached 0.2395. Selection has limited headroom until additional variant types, such as LLM rewrites, are added. Inspect the 26 keyword losses before explaining their cause.

## Pre-retrieval QPP selection

Notebook 07 tested six label-free index-statistics predictors on the four rule variants. The closest to fixed keywords was average SCQ: DCG 0.216915 versus 0.216977. It selected keywords for 497/500 dev queries. Its only deviations were qid 4006 (original tied keywords at DCG 1), qid 4331 (salient sentences gained 0.122325 DCG over keywords), and qid 4372 (salient sentences lost 0.153290 DCG). The net effect was −0.000062 DCG averaged over 500 queries. These cases demonstrate that nearly matching the fixed baseline came from choosing keywords almost everywhere; the predictor did not find a consistent improvement. The complete selections and features are in `results/variants/pre-qpp-dev-*.jsonl`.

## LLM generation quality before retrieval

Notebook 05 produced complete, nonempty outputs, but 148 of 500 keyword rewrites contain no whitespace. Many are joined with hyphens or underscores, which may change Lucene analysis and ranking. Four repeat a word at least five times; qid 4161 repeats “Marseille” until the generation limit. These are format and repetition observations, not a judged hallucination rate. Notebook 09 compared the raw keyword strings with a label-free normalized copy and left descriptions intact.

Notebook 09 confirmed a retrieval failure associated with this formatting: 31 raw keyword queries returned zero pages. All 500 normalized keyword queries returned 1,000 pages, and 20 of those 31 failures recovered the relevant page within the top 1,000. Normalization improved 68 queries and harmed 36 by DCG. Descriptions beat the rule-keyword baseline on 254 queries and lost on 121, so the aggregate gain is broad but not universal. Three-candidate oracle DCG 0.3891 versus fixed description 0.2882 shows substantial remaining room for selection; the oracle uses qrels and is only a ceiling.

## Supervised rule selector pilot

The first score-and-type model was chosen by train-qid cross-validation and reached dev DCG 0.198719, below fixed keywords 0.216977. It chose a non-keyword variant on 115/500 dev queries. Compared with always selecting keywords, those decisions yielded 14 gains, 47 losses, and 54 ties; the other 385 unchanged keyword decisions also tied. The aggregate loss was 0.018258 DCG. This is evidence about this feature set and model pilot, not a conclusion that supervised selection cannot help with additional LLM variants or stronger features.

## Targeted supervised selector

After Notebook 12 supplied train outcomes for both LLM variants, five-fold train-qid CV selected a ridge regressor for the rule-keyword, normalized-LLM-keyword, and LLM-description candidates. It reached dev DCG 0.300824 versus always using LLM description at 0.288223. The difference is 0.012602 DCG, with 77 gains, 77 losses, and 346 ties across 500 queries. A paired 10,000-resample bootstrap interval is [-0.0044, 0.0301], so the observed gain is uncertain. The full query choices and predicted scores are in `results/variants/targeted-supervised-dev-selections.jsonl`.

The model chose description 281 times, normalized LLM keywords 157 times, and rule keywords 62 times. It increased S@1 from 0.136 to 0.164, but reduced S@100 from 0.556 to 0.536 and S@1000 from 0.764 to 0.740. Future analysis should inspect which of the 77 losses remove a retrieved relevant page at these cutoffs, then evaluate any changed method on independent qids. The three-variant oracle's 0.389094 DCG is a relevance-informed ceiling, not a deployable selector.

Of the 157 normalized-LLM-keyword choices, 58 gained DCG, 51 lost, and 48 tied versus description. Of the 62 rule-keyword choices, 19 gained, 26 lost, and 17 tied. Selected descriptions are the 281 remaining ties. Large changes illustrate both directions; a missing rank means the relevant page was outside the top 1,000:

| qid | Chosen variant | Chosen rank | Description rank | DCG change |
|---|---|---:|---:|---:|
| 4137 | normalized LLM keywords | missing | 1 | -1.0000 |
| 4476 | rule keywords | missing | 1 | -1.0000 |
| 4020 | rule keywords | 243 | 1 | -0.8739 |
| 4420 | rule keywords | 1 | 750 | +0.8953 |
| 4463 | rule keywords | 1 | 175 | +0.8659 |
| 4118 | normalized LLM keywords | 1 | 50 | +0.8237 |

These ranks identify decisions to inspect, but do not establish whether query wording, score calibration, or retrieval noise caused them.

## Nested validation of model choice

Notebook 15 nested the model-choice step inside five train-query holdout folds. The full procedure reached DCG 0.398961 on those 500 held-out predictions versus fixed LLM description 0.394048, a difference of 0.004913. It improved 85 queries, harmed 91, and tied 324. Its paired 95% bootstrap interval for mean DCG difference was [-0.0136, 0.0235]. Ridge won the inner comparison in two outer folds and forest in three. S@100 fell from 0.654 to 0.618, so the same cutoff tradeoff appeared on train holdouts. These folds reuse the current train batch; independent new queries are needed to confirm a generalization gain.

## BM25 versus RM3

The first dev run (500 queries) gave DCG 0.0728 for BM25 and 0.0338 for RM3 with 10 terms, 10 feedback documents, and original-query weight 0.5. Exact metrics and per-query files are in `results/baselines/`; TREC run files are saved locally and excluded from Git.

| Per-query DCG comparison | Queries |
|---|---:|
| RM3 improves | 19 |
| RM3 worsens | 132 |
| Tie | 349 |

BM25 found the relevant page in the top 1,000 for 144 queries; RM3 found it for 66. RM3 recovered 10 pages BM25 missed, but lost 88 that BM25 found. Both missed 346. Success@10 fell from 32 to 14 queries. The per-query files reproduce both aggregate metrics exactly.

Examples to inspect with the original query text and retrieved pages:

| qid | Query clues (paraphrased) | BM25 rank | RM3 rank | Direction |
|---|---|---:|---:|---|
| 4006 | Punk film; road trip, revenge, spiky-haired character, tow truck | 1 | 725 | large loss |
| 4410 | Duo's upbeat song; outdoor roller-skating music video | 1 | 661 | large loss |
| 4289 | Unusual four-wheeled machine with a large engine; Art Deco styling | 1 | 424 | large loss |
| 4475 | Old island railway carriages with paired cars and wooden frames | 7 | outside top 1,000 | lost hit |
| 4138 | Philosophical book on faith and love, connected to a larger work | 9 | 1 | large gain |
| 4099 | Pianist who moved across countries during twentieth-century upheaval | 4 | 1 | large gain |
| 4235 | Fictional son drawn back into his father's criminal family | outside top 1,000 | 76 | recovered hit |

The 500 dev queries average about 216 words. Mean lengths for RM3 gains, losses, and ties are about 222, 216, and 216 words respectively, so query length alone does not explain the differences. The rank changes establish that RM3 harms this configuration, but do not identify why. Inspect feedback terms and the top retrieved pages for these cases before attributing the effect to false details, topic drift, or another cause. The dev query JSONL is saved locally under `data/` and excluded from Git.

Notes from reading queries and failed retrievals.

## Query phenomena (from reading ~20 dev queries)
- Hedging ("maybe", "I think"):
- Explicit negations ("NOT a cartoon"):
- Likely false details:
- Comparisons to other items ("like X meets Y"):

## BM25 failure cases
| qid | rank of relevant doc | why it failed |
|---|---|---|
