"""Label-free QPP features from a ranked list of retrieval scores.

These are explicitly defined score-only baselines, not a claimed reproduction
of every normalized predictor in Arabzadeh et al. (SIGIR 2026).
"""

from statistics import mean, pstdev


def score_features(scores):
    """Return high-is-better predictors from descending BM25 scores."""
    top = list(scores[:100])
    if not top:
        return {name: 0.0 for name in
                ("nqc_100", "nqc_mean_100", "top1", "top10_mean", "gap_1_10")}
    avg = mean(top)
    std = pstdev(top)
    top10 = top[:10]
    tenth = top10[-1]
    return {
        "nqc_100": std,
        "nqc_mean_100": std / max(abs(avg), 1e-9),
        "top1": top[0],
        "top10_mean": mean(top10),
        "gap_1_10": (top[0] - tenth) / max(abs(top[0]), 1e-9),
    }
