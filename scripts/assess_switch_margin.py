"""Train-only exploratory check of conservative switches from LLM description.

The predeclared margin grid is selected inside four inner qid folds for each
of five outer qid folds. This pilot does not change the frozen batch-00 model
or the primary held-out evaluation plan.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.selection import ORDER, aggregate, feature_matrix, jsonl, models, text_map

TRAIN = ROOT / 'results' / 'train'
VARIANTS = ROOT / 'data' / 'variants'
MARGINS = (0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2)
rows = ([row for row in jsonl(TRAIN / 'train-rule-batch-00-pervariant.jsonl')
         if row['variant'] == 'keywords'] +
        jsonl(TRAIN / 'train-llm-batch-00-pervariant.jsonl'))
outcomes = {(row['qid'], row['variant']): row for row in rows}
features = {(row['qid'], row['variant']): row['score_features'] for row in rows}
qids = sorted({row['qid'] for row in rows}, key=int)
assert len(qids) == 500 and len(rows) == len(outcomes) == 1500
texts = text_map([VARIANTS / 'variants-train-en.jsonl',
                  VARIANTS / 'variants-llm-train-batch-00-eval.jsonl'])
X, index = feature_matrix(qids, features, texts)
y = np.asarray([outcomes[(qid, kind)]['DCG'] for qid in qids for kind in ORDER])
groups = np.repeat(qids, len(ORDER))

def choose_with_margin(qid_list, prediction, margin):
    chosen = {}
    for qid in qid_list:
        alternative = max(ORDER[:2], key=lambda kind: prediction[index[(qid, kind)]])
        chosen[qid] = (alternative if prediction[index[(qid, alternative)]] >
                       prediction[index[(qid, 'llm_description')]] + margin
                       else 'llm_description')
    return chosen

# Descriptive out-of-fold screen. Its best grid value is exploratory because
# the same qids are used both to pick the margin and report this score.
oof = np.full(len(y), np.nan)
for fit_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups):
    model = models()['ridge_10']
    model.fit(X[fit_idx], y[fit_idx])
    oof[test_idx] = model.predict(X[test_idx])
screen = {str(margin): aggregate(qids, choose_with_margin(qids, oof, margin),
                                 outcomes)['DCG'] for margin in MARGINS}

# Honest outer-fold estimate of the margin-selection procedure.
outer_choices = {}
folds = []
for fold, (fit_idx, test_idx) in enumerate(
        GroupKFold(n_splits=5).split(X, y, groups), start=1):
    fit_qids = sorted(set(groups[fit_idx]), key=int)
    test_qids = sorted(set(groups[test_idx]), key=int)
    inner_oof = np.full(len(y), np.nan)
    for inner_fit, inner_test in GroupKFold(n_splits=4).split(
            X[fit_idx], y[fit_idx], groups[fit_idx]):
        model = models()['ridge_10']
        model.fit(X[fit_idx[inner_fit]], y[fit_idx[inner_fit]])
        inner_oof[fit_idx[inner_test]] = model.predict(X[fit_idx[inner_test]])
    inner_scores = {margin: aggregate(
        fit_qids, choose_with_margin(fit_qids, inner_oof, margin), outcomes)['DCG']
        for margin in MARGINS}
    margin = max(MARGINS, key=lambda value: inner_scores[value])
    fixed_inner = aggregate(fit_qids, {qid: 'llm_description' for qid in fit_qids},
                            outcomes)['DCG']
    model = models()['ridge_10']
    model.fit(X[fit_idx], y[fit_idx])
    prediction = np.full(len(y), np.nan)
    prediction[test_idx] = model.predict(X[test_idx])
    chosen = (choose_with_margin(test_qids, prediction, margin)
              if inner_scores[margin] > fixed_inner
              else {qid: 'llm_description' for qid in test_qids})
    assert not (set(outer_choices) & set(chosen))
    outer_choices.update(chosen)
    folds.append({'fold': fold, 'margin': margin,
                  'inner_selected_DCG': inner_scores[margin],
                  'inner_fixed_DCG': fixed_inner,
                  'outer_selected_DCG': aggregate(test_qids, chosen, outcomes)['DCG']})
assert len(outer_choices) == 500
fixed = aggregate(qids, {qid: 'llm_description' for qid in qids}, outcomes)
nested = aggregate(qids, outer_choices, outcomes)
deltas = np.asarray([outcomes[(qid, outer_choices[qid])]['DCG'] -
                     outcomes[(qid, 'llm_description')]['DCG'] for qid in qids])
bootstrap = np.random.default_rng(42).choice(
    deltas, size=(10000, len(qids)), replace=True).mean(axis=1)
summary = {
    'purpose': 'exploratory train-only margin pilot; frozen ridge remains primary',
    'candidate_margins': MARGINS,
    'train_oof_screen_DCG': screen,
    'nested_folds': folds,
    'nested_selected': nested,
    'fixed_description': fixed,
    'nested_switches': sum(kind != 'llm_description' for kind in outer_choices.values()),
    'paired_vs_fixed_description': {
        'mean_DCG_difference': float(deltas.mean()),
        'wins': int((deltas > 0).sum()),
        'losses': int((deltas < 0).sum()),
        'ties': int((deltas == 0).sum()),
        'bootstrap_resamples': 10000,
        'bootstrap_seed': 42,
        'bootstrap_95_percentile': np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    },
}
(TRAIN / 'switch-margin-pilot-metrics.json').write_text(
    json.dumps(summary, indent=2), encoding='utf-8')
print('Train-only margin pilot: best screened margin',
      max(screen, key=screen.get), 'screen DCG', round(max(screen.values()), 6),
      'nested DCG', round(nested['DCG'], 6),
      'fixed DCG', round(fixed['DCG'], 6))
