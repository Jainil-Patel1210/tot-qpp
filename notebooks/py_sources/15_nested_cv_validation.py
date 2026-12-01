"""Nested, train-only validation of the targeted model-selection procedure.

The outer five folds estimate selection quality. Within each outer training
split, four inner folds choose between fixed description and the three
predefined regressors. Neither model choice nor fitting sees outer labels.
No dev outcomes are read by this script.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.selection import (ORDER, aggregate, choose, feature_matrix,
                              jsonl, models, text_map)

TRAIN = ROOT / 'results' / 'train'
VARIANTS = ROOT / 'data' / 'variants'
rule_path = TRAIN / 'train-rule-batch-00-pervariant.jsonl'
llm_path = TRAIN / 'train-llm-batch-00-pervariant.jsonl'
rule_rows = [row for row in jsonl(rule_path) if row['variant'] == 'keywords']
llm_rows = jsonl(llm_path)
rows = rule_rows + llm_rows
outcomes = {(row['qid'], row['variant']): row for row in rows}
features = {(row['qid'], row['variant']): row['score_features'] for row in rows}
qids = sorted({row['qid'] for row in rows}, key=int)
assert len(qids) == 500 and len(rows) == len(outcomes) == 1500
assert set(outcomes) == {(qid, kind) for qid in qids for kind in ORDER}
rule_manifest = json.loads((TRAIN / 'train-rule-batch-00-manifest.json').read_text())
llm_manifest = json.loads((TRAIN / 'train-llm-batch-00-manifest.json').read_text())
assert rule_manifest['qid_sha256'] == llm_manifest['qid_sha256']
assert hashlib.sha256('\n'.join(qids).encode()).hexdigest() == rule_manifest['qid_sha256']
texts = text_map([VARIANTS / 'variants-train-en.jsonl',
                  VARIANTS / 'variants-llm-train-batch-00-eval.jsonl'])
assert all(key in texts for key in outcomes)
X, index = feature_matrix(qids, features, texts)
y = np.asarray([outcomes[(qid, kind)]['DCG'] for qid in qids for kind in ORDER])
groups = np.repeat(qids, len(ORDER))
assert X.shape == (1500, 17) and len(y) == len(groups) == len(X)

outer_choices = {}
outer_records = {}
folds = []
for fold, (fit_idx, test_idx) in enumerate(
        GroupKFold(n_splits=5).split(X, y, groups), start=1):
    fit_qids = sorted(set(groups[fit_idx]), key=int)
    test_qids = sorted(set(groups[test_idx]), key=int)
    assert len(fit_qids) == 400 and len(test_qids) == 100
    assert not (set(fit_qids) & set(test_qids))
    fixed_inner = aggregate(
        fit_qids, {qid: 'llm_description' for qid in fit_qids}, outcomes)
    inner_scores = {}
    for name in models():
        oof = np.full(len(y), np.nan)
        for inner_fit, inner_test in GroupKFold(n_splits=4).split(
                X[fit_idx], y[fit_idx], groups[fit_idx]):
            model = models()[name]
            model.fit(X[fit_idx[inner_fit]], y[fit_idx[inner_fit]])
            oof[fit_idx[inner_test]] = model.predict(X[fit_idx[inner_test]])
        assert np.isfinite(oof[fit_idx]).all()
        inner_choices = choose(fit_qids, index, oof)
        inner_scores[name] = aggregate(fit_qids, inner_choices, outcomes)['DCG']
    best = max(inner_scores, key=inner_scores.get)
    strategy = best if inner_scores[best] > fixed_inner['DCG'] else 'fixed_llm_description'
    predictions = np.full(len(y), np.nan)
    if strategy == 'fixed_llm_description':
        chosen = {qid: 'llm_description' for qid in test_qids}
    else:
        model = models()[strategy]
        model.fit(X[fit_idx], y[fit_idx])
        predictions[test_idx] = model.predict(X[test_idx])
        chosen = choose(test_qids, index, predictions)
    assert not (set(outer_choices) & set(chosen))
    outer_choices.update(chosen)
    heldout = aggregate(test_qids, chosen, outcomes)
    folds.append({
        'fold': fold,
        'fit_qids': len(fit_qids),
        'heldout_qids': len(test_qids),
        'inner_fixed_description_DCG': fixed_inner['DCG'],
        'inner_model_DCG': inner_scores,
        'selected_strategy': strategy,
        'heldout_selected_metrics': heldout,
        'heldout_fixed_description_metrics': aggregate(
            test_qids, {qid: 'llm_description' for qid in test_qids}, outcomes),
        'heldout_chosen_types': dict(Counter(chosen.values())),
    })
    for qid in test_qids:
        outer_records[qid] = {
            'qid': qid,
            'outer_fold': fold,
            'selected_strategy': strategy,
            'selected_variant': chosen[qid],
            'selected_DCG': outcomes[(qid, chosen[qid])]['DCG'],
            'fixed_description_DCG': outcomes[(qid, 'llm_description')]['DCG'],
            'predicted_scores': (
                {kind: float(predictions[index[(qid, kind)]]) for kind in ORDER}
                if strategy != 'fixed_llm_description' else None),
        }
    print('Outer fold', fold, 'strategy', strategy,
          'heldout DCG', round(heldout['DCG'], 4), flush=True)

assert len(outer_choices) == len(outer_records) == 500
assert set(outer_choices) == set(qids)
selected = aggregate(qids, outer_choices, outcomes)
fixed = aggregate(qids, {qid: 'llm_description' for qid in qids}, outcomes)
oracle = aggregate(qids, {
    qid: max(ORDER, key=lambda kind: outcomes[(qid, kind)]['DCG'])
    for qid in qids}, outcomes)
deltas = np.asarray([outer_records[qid]['selected_DCG'] -
                     outer_records[qid]['fixed_description_DCG'] for qid in qids])
bootstrap = np.random.default_rng(42).choice(
    deltas, size=(10000, len(qids)), replace=True).mean(axis=1)
summary = {
    'protocol': 'five outer GroupKFold folds; four inner GroupKFold folds on each outer training split',
    'selection_rule': 'inner mean DCG; fixed description wins ties',
    'candidate_order': ORDER,
    'train_qids': len(qids),
    'qid_sha256': rule_manifest['qid_sha256'],
    'rule_outcomes_sha256': hashlib.sha256(rule_path.read_bytes()).hexdigest(),
    'llm_outcomes_sha256': hashlib.sha256(llm_path.read_bytes()).hexdigest(),
    'feature_count': X.shape[1],
    'folds': folds,
    'nested_selected': selected,
    'fixed_description': fixed,
    'three_variant_oracle': oracle,
    'selected_strategy_counts': dict(Counter(fold['selected_strategy'] for fold in folds)),
    'chosen_type_counts': dict(Counter(outer_choices.values())),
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
(TRAIN / 'nested-cv-batch-00-metrics.json').write_text(
    json.dumps(summary, indent=2), encoding='utf-8')
with (TRAIN / 'nested-cv-batch-00-selections.jsonl').open('w', encoding='utf-8') as out:
    for qid in qids:
        out.write(json.dumps(outer_records[qid]) + '\n')
print('Nested CV DCG: selected', round(selected['DCG'], 6),
      'fixed description', round(fixed['DCG'], 6),
      'oracle', round(oracle['DCG'], 6), flush=True)
print('Saved nested CV metrics and 500 held-out selections', flush=True)
