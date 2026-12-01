"""Shared, label-free features and fixed models for the targeted selector."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
SCORE_NAMES = ['nqc_100', 'nqc_mean_100', 'top1', 'top10_mean', 'gap_1_10']


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def text_map(paths):
    rows = [row for path in paths for row in jsonl(path)]
    return {(row['qid'], row['variant']): row['text'] for row in rows}


def choose(qids, index, predictions):
    return {qid: max(ORDER, key=lambda kind: predictions[index[(qid, kind)]])
            for qid in qids}


def aggregate(qids, chosen, outcomes):
    return {metric: sum(outcomes[(qid, chosen[qid])][metric] for qid in qids) / len(qids)
            for metric in METRICS}


def feature_matrix(qids, features, texts):
    vectors = []
    index = {}
    for qid in qids:
        base = {}
        for kind in ORDER:
            f = features[(qid, kind)]
            words = texts[(qid, kind)].split()
            base[kind] = [f[name] for name in SCORE_NAMES] + [
                len(words), len({word.casefold() for word in words})]
        center = np.mean([base[kind] for kind in ORDER], axis=0)
        for kind in ORDER:
            index[(qid, kind)] = len(vectors)
            values = np.asarray(base[kind], dtype=float)
            vectors.append([float(kind == candidate) for candidate in ORDER] +
                           values.tolist() + (values - center).tolist())
    matrix = np.asarray(vectors, dtype=float)
    assert np.isfinite(matrix).all()
    return matrix, index


def models():
    """Candidate configurations fixed before evaluating dev outcomes."""
    return {
        'ridge_10': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'forest_5': RandomForestRegressor(
            n_estimators=250, max_depth=5, min_samples_leaf=8,
            random_state=42, n_jobs=-1),
        'hist_gbdt_15': HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, random_state=42),
    }
