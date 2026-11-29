"""Metrics for single-relevant-document retrieval + significance tests.

With the relevant document at rank r (None if not retrieved):
    DCG = 1 / log2(r + 1),  RR = 1 / r,  Success@k = 1[r <= k]
"""
import math

METRICS = ["DCG", "RR", "S@1", "S@10", "S@100", "S@1000"]


def rank_of(ranked_docids, relevant):
    try:
        return ranked_docids.index(relevant) + 1
    except ValueError:
        return None


def per_query(run, qrels):
    """run: {qid: [docid, ...]}, qrels: {qid: docid} -> {qid: {metric: value, 'rank': r}}."""
    out = {}
    for qid, rel in qrels.items():
        r = rank_of(list(run.get(qid, [])), rel)
        out[qid] = {
            "rank": r,
            "DCG": 1 / math.log2(r + 1) if r else 0.0,
            "RR": 1 / r if r else 0.0,
            "S@1": float(bool(r and r <= 1)),
            "S@10": float(bool(r and r <= 10)),
            "S@100": float(bool(r and r <= 100)),
            "S@1000": float(bool(r and r <= 1000)),
        }
    return out


def aggregate(pq):
    n = len(pq)
    return {m: sum(v[m] for v in pq.values()) / n for m in METRICS}


def evaluate(run, qrels):
    pq = per_query(run, qrels)
    return aggregate(pq), pq


def paired_wilcoxon(pq_a, pq_b, metric="DCG", n_comparisons=1):
    """Two-sided paired Wilcoxon signed-rank test between two systems,
    with Bonferroni correction for n_comparisons. Returns (statistic, corrected p)."""
    from scipy.stats import wilcoxon
    qids = sorted(set(pq_a) & set(pq_b))
    a = [pq_a[q][metric] for q in qids]
    b = [pq_b[q][metric] for q in qids]
    if all(x == y for x, y in zip(a, b)):
        return 0.0, 1.0
    stat, p = wilcoxon(a, b)
    return float(stat), min(1.0, p * n_comparisons)


def oracle_gap_closed(selected, original, oracle):
    """Fraction of the gap between the original query and the oracle variant that a selector closes."""
    gap = oracle - original
    return (selected - original) / gap if gap > 0 else float("nan")
