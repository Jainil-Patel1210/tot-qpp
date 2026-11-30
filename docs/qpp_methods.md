# QPP selection protocol

The methodological reference is [Arabzadeh et al., SIGIR 2026](https://arxiv.org/abs/2604.22661): predict a score for each variant of the same information need, select the highest predicted score, and evaluate the chosen variant against the original and oracle. The current ToT experiment uses DCG as the primary retrieval outcome.

## Fixed candidate set and evaluation

Candidate order is `original`, `clean`, `keywords`, `salient_sentences`. Score ties choose the first candidate in that order. Predictors use no qrels. We report every predetermined predictor separately; choosing the best predictor after reading the 500 dev labels would make its reported dev performance optimistic. A selected variant must beat the fixed keywords baseline (DCG 0.216977) to add value beyond a fixed rewrite. The oracle is 0.239521 DCG.

## Local score-only baselines

`notebooks/py_sources/06_score_qpp_selection.py` reads the four saved top-1,000 TREC runs and the per-query evaluation. Its predictors use the top 100 BM25 scores $s_1,\dots,s_{100}$, except for the top-ten mean and rank-one-to-ten gap:

- `nqc_100`: population standard deviation of the top 100 scores.
- `nqc_mean_100`: that standard deviation divided by the absolute top-100 mean (with a small zero guard). This is our explicit score normalization, not a claim to match the paper's collection-normalized NQC.
- `top1`: highest score; `top10_mean`: mean of the first ten scores.
- `gap_1_10`: $(s_1-s_{10})/|s_1|$ with a zero guard.

These features require retrieved scores and therefore are **post-retrieval** predictors. The code records each selection and aggregate metrics. No parameter was fitted on dev.

## Index-statistics predictors completed on Kaggle

`07_pre_qpp_selection.ipynb` uses Pyserini's [Lucene Index Reader API](https://github.com/castorini/pyserini/blob/master/docs/usage-indexreader.md) to analyze each variant and fetch document frequency $df_t$ and collection frequency $cf_t$. Let $N$ be the indexed document count and $T$ the collection token count. It excludes out-of-vocabulary terms, then calculates:

- `idf_avg`, `idf_max`, `idf_sum` from $\log((N+1)/(df_t+1))$.
- `ictf_avg` from $\log((T+1)/(cf_t+1))$.
- `scq_avg` from $(1+\log cf_t)\,\mathrm{IDF}_t$.
- `scs_full` as $\sum_t p(t\mid q)\log[p(t\mid q)/p(t\mid C)]$, with $p(t\mid q)$ from analyzed query counts and $p(t\mid C)=cf_t/T$.

These are label-free **pre-retrieval** features. They do not require candidate result lists at decision time. Their exact formulas are recorded here because names such as SCQ and normalized NQC have multiple implementations in the literature. Notebook 07 completed on Kaggle CPU using the 6,407,814-document index. Exact output is in `results/variants/pre-qpp-dev-*.json*`.
