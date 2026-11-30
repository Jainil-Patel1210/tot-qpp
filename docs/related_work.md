# Related work and project positioning

Checked 30 November 2026. This is a targeted literature check, not a claim that every relevant paper has been found.

| Work | What it covers | Implication for this project |
|---|---|---|
| [Arabzadeh et al., *Can QPP Choose the Right Query Variant?* (SIGIR 2026)](https://arxiv.org/abs/2604.22661) | QPP-based variant selection for ad-hoc retrieval and RAG | Methodological starting point. Test transfer to ToT and add a supervised selector. |
| [Mukhopadhyay et al., *Single-Turn LLM Reformulation...* (TREC 2025 ToT)](https://trec.nist.gov/pubs/trec34/papers/mst.tot.pdf) | One LLM rewrite followed by a multistage retrieval/reranking pipeline; discusses poor pseudo-relevance feedback when initial recall is weak | Rewriting and RM3 limitations are known in ToT. Compare original, fixed rewrites, and per-query selection. |
| [Sotic and Kamps, *Hedge Removal, Query Drift, and the Simulation Gap...* (TREC 2025 ToT)](https://trec.nist.gov/pubs/trec34/papers/UAmsterdam.tot.pdf) | Hedge removal, negation handling, and RM3; reports RM3 degradation and differing effects on simulated versus human queries | Hedge removal is a baseline, not a novelty claim. Our RM3 drop is directionally consistent, though on a different dataset and configuration. |
| [Nader and Santos, *Retriever-Aligned Query Rewriting...* (TREC 2025 ToT)](https://trec.nist.gov/pubs/trec34/papers/ufmg.tot.pdf) | Trains a rewriting model from retrieval preferences and explores multiple reformulations | Multiple rewrites and learned rewriting are related, but selection from fixed candidates using QPP features is a different experimental question. |
| [Adhikary et al., *Query Reformulation and Layered Retrieval...* (TREC 2024 ToT)](https://trec.nist.gov/pubs/trec33/papers/IISER-K.tot.pdf) | Query reformulation and layered retrieval | Do not claim query reformulation itself is new for ToT. |

## Defensible contribution statement

Evaluate whether QPP features can **select among query variants for individual NTCIR-19 ToT queries**, compare that choice with fixed variant types and the per-query oracle, and test whether a supervised selector closes more of the oracle gap. The current targeted search did not identify a direct ToT study with this exact comparison; a broader literature review is still needed before claiming first-of-its-kind novelty.

## Design consequences

- Report each fixed variant type as a baseline. A selector is useful only if it beats the best fixed type, not merely the original query.
- Separate rule-based and LLM-generated variants when analyzing the oracle and selector.
- Keep train and dev separate. Tune or train only on train; report final comparisons on dev.
- Investigate whether the NTCIR queries resemble the simulated or human queries discussed by Sotic and Kamps before generalizing results to real user queries.
