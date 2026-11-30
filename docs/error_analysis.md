# Error analysis

## BM25 versus RM3

The first dev run (500 queries) gave DCG 0.0728 for BM25 and 0.0338 for RM3 with 10 terms, 10 feedback documents, and original-query weight 0.5. Download `rm3-dev-perquery.jsonl` and `rm3-dev.run` from Kaggle, compare each query with the saved BM25 files, and inspect the largest losses and gains. Check whether feedback promotes plausible but wrong entities in long, uncertain queries before interpreting the aggregate drop.

Notes from reading queries and failed retrievals.

## Query phenomena (from reading ~20 dev queries)
- Hedging ("maybe", "I think"):
- Explicit negations ("NOT a cartoon"):
- Likely false details:
- Comparisons to other items ("like X meets Y"):

## BM25 failure cases
| qid | rank of relevant doc | why it failed |
|---|---|---|
