# Text-only pre-retrieval selector pilot

Run locally on 2 December 2026 while the user prepares/runs Notebook 21. No extra Kaggle execution is required. `notebooks/22_text_only_selector.ipynb` wraps the executed implementation in `notebooks/py_sources/22_text_only_selector.py`.

Question: can a selector choose among the three candidates before searching, so inference performs one BM25 search rather than three? The fixed-description baseline already uses one search; this experiment needs to beat that baseline or offer another measurable benefit to justify its complexity. All candidates still need to be produced, including both LLM rewrites.

The pilot uses 27 features: three variant indicators, 12 lexical/text features, and their within-query centered versions. Counts describe length, uniqueness, digits, capitalization, hedges, negation, broad entity-type cue words, overlap with the original, digit retention and compression. These are explicit heuristics, not named-entity recognition or a hallucination detector. No retrieved scores or relevance labels enter the feature calculation.

A fixed StandardScaler + ridge model (`alpha=10`) was evaluated with five GroupKFold splits across 500 complete train qids 0001–0500; each query's three variants remain in one fold. Folds fit their own scalers and regressors. No hyperparameters were tuned and no dev, batch-01 or fresh-query labels were read. Feature choices are exploratory on a collection already studied; this is not an independent final test.

| Train out-of-fold method | DCG | S@1 | S@10 | S@1000 |
|---|---:|---:|---:|---:|
| Fixed LLM description | 0.3940 | 0.234 | 0.448 | 0.858 |
| Text-only ridge | 0.3890 | 0.226 | 0.440 | 0.848 |

Paired DCG difference: **−0.00506**, 95% query-bootstrap interval **[−0.01998, +0.00981]**, 10,000 resamples, seed 42; 54 wins, 51 losses and 395 ties. Choices: 363 descriptions, 129 normalized LLM keywords, 8 rule keywords. This does not establish an improvement, equivalence or noninferiority. The interval conditions on the fitted folds and omits retraining variability.

The model fitted to all 500 training qids is preserved in `results/models/text-only-ridge-weights.json`, including 27 coefficients, scaling values, feature order, train/source hashes and implementation hash. Reconstructed predictions matched the fitted pipeline. Train-fold metrics and per-query selections are saved under `results/train/text-only-selector-train-cv-*`.

Retain this as a cost-oriented negative/uncertain pilot rather than replacing fixed description or the earlier frozen post-retrieval selector. RRF's stronger measured ranking result remains the baseline for quality improvements. Notebook 21's semantic reranking is the active performance experiment; unused queries remain reserved for confirmation of any chosen recipe.
