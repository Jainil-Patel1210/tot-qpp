# Error analysis

## BM25 versus RM3

The first dev run (500 queries) gave DCG 0.0728 for BM25 and 0.0338 for RM3 with 10 terms, 10 feedback documents, and original-query weight 0.5. Exact metrics and per-query files are in `results/baselines/`; TREC run files are saved locally and excluded from Git.

| Per-query DCG comparison | Queries |
|---|---:|
| RM3 improves | 19 |
| RM3 worsens | 132 |
| Tie | 349 |

BM25 found the relevant page in the top 1,000 for 144 queries; RM3 found it for 66. RM3 recovered 10 pages BM25 missed, but lost 88 that BM25 found. Both missed 346. Success@10 fell from 32 to 14 queries. The per-query files reproduce both aggregate metrics exactly.

Examples to inspect with the original query text and retrieved pages:

| qid | BM25 rank | RM3 rank | Direction |
|---|---:|---:|---|
| 4006 | 1 | 725 | large loss |
| 4410 | 1 | 661 | large loss |
| 4289 | 1 | 424 | large loss |
| 4475 | 7 | outside top 1,000 | lost hit |
| 4138 | 9 | 1 | large gain |
| 4099 | 4 | 1 | large gain |
| 4235 | outside top 1,000 | 76 | recovered hit |

The rank changes establish that RM3 harms this configuration, but do not identify why. Inspect query wording, feedback terms, and the top retrieved pages for these cases before attributing the effect to false details, topic drift, or another cause.

Notes from reading queries and failed retrievals.

## Query phenomena (from reading ~20 dev queries)
- Hedging ("maybe", "I think"):
- Explicit negations ("NOT a cartoon"):
- Likely false details:
- Comparisons to other items ("like X meets Y"):

## BM25 failure cases
| qid | rank of relevant doc | why it failed |
|---|---|---|
