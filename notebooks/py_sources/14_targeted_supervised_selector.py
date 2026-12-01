"""Train-only model choice for the three-candidate ToT selector.

Run locally after Notebook 12 outputs are saved. Five-fold grouped train CV
chooses between a fixed LLM-description baseline and predefined regressors.
Only after that choice does this script load dev outcomes and evaluate it.
The best learned model is also reported separately for error analysis.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.qpp.score import score_features

TRAIN = ROOT / 'results' / 'train'
DEV = ROOT / 'results' / 'variants'
ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
SCORE_NAMES = ['nqc_100', 'nqc_mean_100', 'top1', 'top10_mean', 'gap_1_10']
assert (TRAIN / 'train-llm-batch-00-pervariant.jsonl').is_file(), (
    'Notebook 12 results are required before running the selector')
assert (ROOT / 'data' / 'variants' / 'variants-llm-train-batch-00-eval.jsonl').is_file(), (
    'Save Notebook 12 evaluation variants under data/variants/ first')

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
    # Fixed before reading dev outcomes; no dev-driven hyperparameter search.
    return {
        'ridge_10': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'forest_5': RandomForestRegressor(
            n_estimators=250, max_depth=5, min_samples_leaf=8,
            random_state=42, n_jobs=-1),
        'hist_gbdt_15': HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, random_state=42),
    }

train_rule = [row for row in jsonl(TRAIN / 'train-rule-batch-00-pervariant.jsonl')
              if row['variant'] == 'keywords']
train_llm = jsonl(TRAIN / 'train-llm-batch-00-pervariant.jsonl')
train_rows = train_rule + train_llm
train_outcomes = {(row['qid'], row['variant']): row for row in train_rows}
train_features = {(row['qid'], row['variant']): row['score_features']
                  for row in train_rows}
train_qids = sorted({row['qid'] for row in train_rows}, key=int)
assert len(train_qids) == 500 and len(train_rows) == len(train_outcomes) == 1500
assert set(train_outcomes) == {(qid, kind) for qid in train_qids for kind in ORDER}
rule_manifest = json.loads((TRAIN / 'train-rule-batch-00-manifest.json').read_text())
llm_manifest = json.loads((TRAIN / 'train-llm-batch-00-manifest.json').read_text())
assert rule_manifest['qid_sha256'] == llm_manifest['qid_sha256']
train_texts = text_map([
    ROOT / 'data' / 'variants' / 'variants-train-en.jsonl',
    ROOT / 'data' / 'variants' / 'variants-llm-train-batch-00-eval.jsonl',
])
assert all(key in train_texts for key in train_outcomes)
X_train, train_index = feature_matrix(train_qids, train_features, train_texts)
y_train = np.asarray([train_outcomes[(qid, kind)]['DCG']
                      for qid in train_qids for kind in ORDER], dtype=float)
groups = np.repeat(train_qids, len(ORDER))

fixed_train = aggregate(train_qids,
                        {qid: 'llm_description' for qid in train_qids},
                        train_outcomes)
cv_results = {}
for name, model in models().items():
    oof = np.full(len(y_train), np.nan)
    for fit, heldout in GroupKFold(n_splits=5).split(X_train, y_train, groups):
        model.fit(X_train[fit], y_train[fit])
        oof[heldout] = model.predict(X_train[heldout])
    assert np.isfinite(oof).all()
    chosen = choose(train_qids, train_index, oof)
    cv_results[name] = {**aggregate(train_qids, chosen, train_outcomes),
                        'chosen_types': dict(Counter(chosen.values()))}

best_learned = max(cv_results, key=lambda name: cv_results[name]['DCG'])
# Fixed baseline wins a tie; all choices use train-only CV outcomes.
selected_strategy = 'fixed_llm_description'
if cv_results[best_learned]['DCG'] > fixed_train['DCG']:
    selected_strategy = best_learned
model = models()[best_learned]
model.fit(X_train, y_train)
print('Train CV DCG:', {name: round(value['DCG'], 4)
                        for name, value in cv_results.items()},
      'fixed description:', round(fixed_train['DCG'], 4))
print('Selected strategy before dev evaluation:', selected_strategy)

# Save the fitted, train-only ridge as transparent JSON. A future inference
# run can reproduce predictions without relying on a Python pickle artifact.
if selected_strategy == 'ridge_10':
    scaler = model.named_steps['standardscaler']
    ridge = model.named_steps['ridge']
    base_names = SCORE_NAMES + ['word_count', 'distinct_word_count']
    feature_names = ([f'variant_is_{kind}' for kind in ORDER] +
                     base_names + [f'centered_{name}' for name in base_names])
    assert len(feature_names) == X_train.shape[1] == len(ridge.coef_)
    reconstructed = ((X_train - scaler.mean_) / scaler.scale_) @ ridge.coef_ + ridge.intercept_
    assert np.allclose(reconstructed, model.predict(X_train), atol=1e-12)
    weights = {
        'selected_strategy': selected_strategy,
        'candidate_order': ORDER,
        'feature_names': feature_names,
        'training_qid_sha256': rule_manifest['qid_sha256'],
        'train_rule_outcomes_sha256': hashlib.sha256(
            (TRAIN / 'train-rule-batch-00-pervariant.jsonl').read_bytes()).hexdigest(),
        'train_llm_outcomes_sha256': hashlib.sha256(
            (TRAIN / 'train-llm-batch-00-pervariant.jsonl').read_bytes()).hexdigest(),
        'scikit_learn_version': sklearn.__version__,
        'prediction_formula': 'intercept + sum(coefficient * (feature - mean) / scale)',
        'standard_scaler_mean': scaler.mean_.tolist(),
        'standard_scaler_scale': scaler.scale_.tolist(),
        'ridge_alpha': 10.0,
        'ridge_coefficients': ridge.coef_.tolist(),
        'ridge_intercept': float(ridge.intercept_),
        'train_prediction_max_abs_difference': float(np.max(np.abs(
            reconstructed - model.predict(X_train)))),
    }
    model_dir = ROOT / 'results' / 'models'
    model_dir.mkdir(exist_ok=True)
    (model_dir / 'targeted-ridge-weights.json').write_text(
        json.dumps(weights, indent=2), encoding='utf-8')
    print('Saved fitted ridge weights:', model_dir / 'targeted-ridge-weights.json')

# Dev outcomes are loaded only after the train-only strategy is fixed.
dev_rule = {row['qid']: row for row in jsonl(DEV / 'rule-variant-dev-perquery.jsonl')}
dev_llm = {(row['qid'], row['variant']): row
           for row in jsonl(DEV / 'llm-variant-dev-pervariant.jsonl')}
dev_qids = sorted(dev_rule, key=int)
assert len(dev_qids) == 500 and not (set(train_qids) & set(dev_qids))
dev_outcomes = {}
dev_features = {}
scores = defaultdict(list)
with (DEV / 'keywords-dev.run').open() as f:
    for line in f:
        qid, _, _docid, rank, value, _tag = line.split()
        if int(rank) <= 100:
            scores[qid].append((int(rank), float(value)))
assert set(scores) == set(dev_qids)
for qid in dev_qids:
    dev_outcomes[(qid, 'keywords')] = dev_rule[qid]['variants']['keywords']
    dev_features[(qid, 'keywords')] = score_features(
        [value for _, value in sorted(scores[qid])])
    for kind in ORDER[1:]:
        dev_outcomes[(qid, kind)] = dev_llm[(qid, kind)]
        dev_features[(qid, kind)] = dev_llm[(qid, kind)]['score_features']
dev_texts = text_map([
    ROOT / 'data' / 'variants' / 'variants-dev-en.jsonl',
    ROOT / 'data' / 'variants' / 'variants-llm-dev-eval.jsonl',
])
assert all(key in dev_texts for key in dev_outcomes)
X_dev, dev_index = feature_matrix(dev_qids, dev_features, dev_texts)
predictions = model.predict(X_dev)
learned_choices = choose(dev_qids, dev_index, predictions)
chosen = (learned_choices if selected_strategy != 'fixed_llm_description'
          else {qid: 'llm_description' for qid in dev_qids})
oracle = {qid: max(ORDER, key=lambda kind: dev_outcomes[(qid, kind)]['DCG'])
          for qid in dev_qids}

summary = {
    'train_qids': len(train_qids), 'dev_qids': len(dev_qids),
    'candidate_order': ORDER,
    'features': ['variant_type_onehot', 'five_score_features',
                 'word_count', 'distinct_word_count',
                 'seven_within_query_centered_features'],
    'model_selection': 'five-fold GroupKFold by train qid, mean DCG',
    'train_fixed_description': fixed_train,
    'train_cv': cv_results,
    'best_learned_model': best_learned,
    'selected_strategy': selected_strategy,
    'dev_fixed_description': aggregate(dev_qids,
                                       {qid: 'llm_description' for qid in dev_qids},
                                       dev_outcomes),
    'dev_best_learned': aggregate(dev_qids, learned_choices, dev_outcomes),
    'dev_selected': aggregate(dev_qids, chosen, dev_outcomes),
    'dev_oracle': aggregate(dev_qids, oracle, dev_outcomes),
    'dev_learned_chosen_types': dict(Counter(learned_choices.values())),
    'dev_selected_chosen_types': dict(Counter(chosen.values())),
}
paired_dcg = np.asarray([
    dev_outcomes[(qid, chosen[qid])]['DCG'] -
    dev_outcomes[(qid, 'llm_description')]['DCG']
    for qid in dev_qids
])
bootstrap_means = np.random.default_rng(42).choice(
    paired_dcg, size=(10000, len(dev_qids)), replace=True).mean(axis=1)
summary['dev_paired_vs_fixed_description'] = {
    'mean_DCG_difference': float(paired_dcg.mean()),
    'wins': int((paired_dcg > 0).sum()),
    'losses': int((paired_dcg < 0).sum()),
    'ties': int((paired_dcg == 0).sum()),
    'bootstrap_resamples': 10000,
    'bootstrap_seed': 42,
    'bootstrap_95_percentile': np.quantile(
        bootstrap_means, [0.025, 0.975]).tolist(),
}
(DEV / 'targeted-supervised-dev-metrics.json').write_text(json.dumps(summary, indent=2))
with (DEV / 'targeted-supervised-dev-selections.jsonl').open('w') as f:
    for qid in dev_qids:
        f.write(json.dumps({
            'qid': qid,
            'selected_variant': chosen[qid],
            'best_learned_variant': learned_choices[qid],
            'predictions': {kind: float(predictions[dev_index[(qid, kind)]])
                            for kind in ORDER},
            'selected_DCG': dev_outcomes[(qid, chosen[qid])]['DCG'],
            'fixed_description_DCG': dev_outcomes[(qid, 'llm_description')]['DCG'],
        }) + '\n')
print('Dev DCG: fixed', round(summary['dev_fixed_description']['DCG'], 4),
      'learned', round(summary['dev_best_learned']['DCG'], 4),
      'selected strategy', round(summary['dev_selected']['DCG'], 4),
      'oracle', round(summary['dev_oracle']['DCG'], 4))
