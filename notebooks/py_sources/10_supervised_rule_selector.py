"""Local supervised selector pilot on four rule variants.

Run from the project root after Notebook 08 batch 0. Model choice uses only
five-fold cross-validation over train qids. The 500 dev qids are evaluated once
after fitting the chosen model on all 500 train qids. This is a pilot using
score features and variant text length; it is not the planned full LightGBM
ranker and does not include LLM candidates.
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.qpp.score import score_features

ORDER = ['original', 'clean', 'keywords', 'salient_sentences']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
TRAIN = ROOT / 'results' / 'train'
DEV = ROOT / 'results' / 'variants'

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

def texts(path):
    rows = jsonl(path)
    return {(row['qid'], row['variant']): row['text'] for row in rows}

def vector(kind, feats, text):
    # All features are available without relevance judgments at selection time.
    words = text.split()
    return [float(kind == candidate) for candidate in ORDER] + [
        feats['nqc_100'], feats['nqc_mean_100'], feats['top1'],
        feats['top10_mean'], feats['gap_1_10'],
        len(words), len({word.casefold() for word in words}),
    ]

def select(qids, index, predictions):
    return {qid: max(ORDER, key=lambda kind: predictions[index[(qid, kind)]])
            for qid in qids}

def aggregate(qids, chosen, outcomes):
    return {metric: sum(outcomes[(qid, chosen[qid])][metric] for qid in qids) / len(qids)
            for metric in METRICS}

train_rows = jsonl(TRAIN / 'train-rule-batch-00-pervariant.jsonl')
train_texts = texts(ROOT / 'data' / 'variants' / 'variants-train-en.jsonl')
train_qids = sorted({row['qid'] for row in train_rows}, key=int)
assert len(train_qids) == 500 and len(train_rows) == 2000
train_index = {(row['qid'], row['variant']): i for i, row in enumerate(train_rows)}
assert len(train_index) == 2000
assert all((qid, kind) in train_texts and (qid, kind) in train_index
           for qid in train_qids for kind in ORDER)
X_train = np.asarray([vector(row['variant'], row['score_features'],
                             train_texts[(row['qid'], row['variant'])])
                      for row in train_rows], dtype=float)
y_train = np.asarray([row['DCG'] for row in train_rows], dtype=float)
groups = np.asarray([row['qid'] for row in train_rows])
assert np.isfinite(X_train).all() and np.isfinite(y_train).all()
train_outcomes = {(row['qid'], row['variant']): row for row in train_rows}

def models():
    # Fixed before reading dev labels. A simple linear and a nonlinear pilot.
    return {
        'ridge_10': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'forest_5': RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            random_state=42, n_jobs=-1),
    }

cv_results = {}
for name, model in models().items():
    oof = np.full(len(train_rows), np.nan)
    for fit, heldout in GroupKFold(n_splits=5).split(X_train, y_train, groups):
        model.fit(X_train[fit], y_train[fit])
        oof[heldout] = model.predict(X_train[heldout])
    assert np.isfinite(oof).all()
    chosen = select(train_qids, train_index, oof)
    cv_results[name] = {
        **aggregate(train_qids, chosen, train_outcomes),
        'chosen_types': dict(Counter(chosen.values())),
    }

fixed_train = aggregate(train_qids, {qid: 'keywords' for qid in train_qids},
                        train_outcomes)
# Dictionary insertion order fixes a tie in favor of the simpler linear model.
selected_name = max(cv_results, key=lambda name: cv_results[name]['DCG'])
model = models()[selected_name]
model.fit(X_train, y_train)

def load_run_scores(kind):
    by_qid = defaultdict(list)
    with (DEV / f'{kind}-dev.run').open() as f:
        for line in f:
            qid, _, _docid, rank, score, _tag = line.split()
            if int(rank) <= 100:
                by_qid[qid].append((int(rank), float(score)))
    return {qid: [score for _, score in sorted(items)]
            for qid, items in by_qid.items()}

dev_labels = {row['qid']: row for row in jsonl(DEV / 'rule-variant-dev-perquery.jsonl')}
dev_qids = sorted(dev_labels, key=int)
assert len(dev_qids) == 500 and not (set(train_qids) & set(dev_qids))
dev_texts = texts(ROOT / 'data' / 'variants' / 'variants-dev-en.jsonl')
dev_scores = {kind: load_run_scores(kind) for kind in ORDER}
assert all(set(dev_scores[kind]) == set(dev_qids) for kind in ORDER)
dev_index = {(qid, kind): i for i, (qid, kind) in
             enumerate((qid, kind) for qid in dev_qids for kind in ORDER)}
X_dev = np.asarray([
    vector(kind, score_features(dev_scores[kind][qid]), dev_texts[(qid, kind)])
    for qid in dev_qids for kind in ORDER
], dtype=float)
assert np.isfinite(X_dev).all()
predictions = model.predict(X_dev)
chosen = select(dev_qids, dev_index, predictions)
dev_outcomes = {(qid, kind): dev_labels[qid]['variants'][kind]
                for qid in dev_qids for kind in ORDER}
selected_metrics = aggregate(dev_qids, chosen, dev_outcomes)
fixed_dev = aggregate(dev_qids, {qid: 'keywords' for qid in dev_qids}, dev_outcomes)
original_dev = aggregate(dev_qids, {qid: 'original' for qid in dev_qids}, dev_outcomes)
oracle_dev = aggregate(dev_qids,
                       {qid: dev_labels[qid]['oracle_variant'] for qid in dev_qids},
                       dev_outcomes)

summary = {
    'train_batch': 0,
    'train_qids': len(train_qids),
    'dev_qids': len(dev_qids),
    'candidate_order': ORDER,
    'features': ['variant_type_onehot', 'nqc_100', 'nqc_mean_100', 'top1',
                 'top10_mean', 'gap_1_10', 'whitespace_word_count',
                 'distinct_whitespace_word_count'],
    'cv_folds': 5,
    'cv_method': 'GroupKFold by train qid',
    'model_selection_metric': 'train cross-validated DCG',
    'train_fixed_keywords': fixed_train,
    'train_cv': cv_results,
    'selected_model': selected_name,
    'dev_original': original_dev,
    'dev_fixed_keywords': fixed_dev,
    'dev_oracle': oracle_dev,
    'dev_selected': selected_metrics,
    'dev_chosen_types': dict(Counter(chosen.values())),
}
(DEV / 'supervised-rule-dev-metrics.json').write_text(json.dumps(summary, indent=2))
with (DEV / 'supervised-rule-dev-selections.jsonl').open('w') as f:
    for qid in dev_qids:
        kind = chosen[qid]
        f.write(json.dumps({'qid': qid, 'variant': kind,
                            'prediction': float(predictions[dev_index[(qid, kind)]]),
                            'DCG': dev_outcomes[(qid, kind)]['DCG']}) + '\n')
print('Train CV DCG:', {name: round(value['DCG'], 4)
                        for name, value in cv_results.items()})
print('Chosen model:', selected_name)
print('Dev DCG: original', round(original_dev['DCG'], 4),
      'fixed keywords', round(fixed_dev['DCG'], 4),
      'supervised', round(selected_metrics['DCG'], 4),
      'oracle', round(oracle_dev['DCG'], 4))
print('Dev chosen types:', dict(Counter(chosen.values())))
