"""Evaluate the already-fitted targeted selector on untouched qids 0501–1000.

Run locally after saving Notebook 16 and 17 outputs. This script never fits a
model or uses held-out labels to change a model choice or threshold.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.selection import (ORDER, SCORE_NAMES, aggregate, choose,
                              feature_matrix, jsonl, text_map)

TRAIN = ROOT / 'results' / 'train'
HELDOUT = ROOT / 'results' / 'heldout'
VARIANTS = ROOT / 'data' / 'variants'
WEIGHT_PATH = ROOT / 'results' / 'models' / 'targeted-ridge-weights.json'
MANIFEST_PATH = HELDOUT / 'heldout-targeted-batch-01-manifest.json'
ROW_PATH = HELDOUT / 'heldout-targeted-batch-01-pervariant.jsonl'
EVAL_PATH = VARIANTS / 'variants-targeted-batch-01-eval.jsonl'
LLM_PATH = VARIANTS / 'variants-llm-train-batch-01-en.jsonl'
RULE_PATH = VARIANTS / 'variants-train-en.jsonl'
for path in (WEIGHT_PATH, MANIFEST_PATH, ROW_PATH, EVAL_PATH, LLM_PATH, RULE_PATH):
    assert path.is_file(), f'Missing input: {path}'

weights = json.loads(WEIGHT_PATH.read_text(encoding='utf-8'))
manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
train_manifest = json.loads((TRAIN / 'train-rule-batch-00-manifest.json').read_text())
assert weights['selected_strategy'] == 'ridge_10'
assert weights['candidate_order'] == manifest['candidate_order'] == ORDER
assert weights['training_qid_sha256'] == train_manifest['qid_sha256']
assert weights['train_rule_outcomes_sha256'] == hashlib.sha256(
    (TRAIN / 'train-rule-batch-00-pervariant.jsonl').read_bytes()).hexdigest()
assert weights['train_llm_outcomes_sha256'] == hashlib.sha256(
    (TRAIN / 'train-llm-batch-00-pervariant.jsonl').read_bytes()).hexdigest()
assert manifest['rule_sha256'] == hashlib.sha256(RULE_PATH.read_bytes()).hexdigest()
assert manifest['llm_sha256'] == hashlib.sha256(LLM_PATH.read_bytes()).hexdigest()
assert manifest['bm25'] == {'k1': 0.9, 'b': 0.4, 'depth': 1000}
assert manifest['index_documents'] == 6_407_814

rows = jsonl(ROW_PATH)
qids = sorted({row['qid'] for row in rows}, key=int)
assert len(rows) == 1500 and len(qids) == 500
assert qids[0] == '0501' and qids[-1] == '1000'
assert hashlib.sha256('\n'.join(qids).encode()).hexdigest() == manifest['qid_sha256']
assert manifest['qid_sha256'] != weights['training_qid_sha256']
assert all(row['rule_sha256'] == manifest['rule_sha256'] and
           row['llm_sha256'] == manifest['llm_sha256'] for row in rows)
outcomes = {(row['qid'], row['variant']): row for row in rows}
assert len(outcomes) == 1500
assert set(outcomes) == {(qid, kind) for qid in qids for kind in ORDER}
for row in rows:
    rank = row['rank']
    assert rank is None or 1 <= rank <= 1000
    assert math.isclose(row['DCG'], 1 / math.log2(rank + 1) if rank else 0,
                        abs_tol=1e-12)
    assert 0 <= row['retrieved'] <= 1000
    assert all(math.isfinite(value) for value in row['score_features'].values())

features = {(row['qid'], row['variant']): row['score_features'] for row in rows}
texts = text_map([EVAL_PATH])
assert len(texts) == 1500 and set(texts) == set(outcomes)
X, index = feature_matrix(qids, features, texts)
base_names = SCORE_NAMES + ['word_count', 'distinct_word_count']
expected_names = ([f'variant_is_{kind}' for kind in ORDER] + base_names +
                  [f'centered_{name}' for name in base_names])
assert weights['feature_names'] == expected_names
mean = np.asarray(weights['standard_scaler_mean'], dtype=float)
scale = np.asarray(weights['standard_scaler_scale'], dtype=float)
coef = np.asarray(weights['ridge_coefficients'], dtype=float)
assert len(mean) == len(scale) == len(coef) == X.shape[1] == 17
assert np.isfinite(X).all() and np.isfinite(mean).all()
assert np.isfinite(scale).all() and np.isfinite(coef).all()
assert (scale > 0).all()
predictions = ((X - mean) / scale) @ coef + weights['ridge_intercept']
assert np.isfinite(predictions).all()
chosen = choose(qids, index, predictions)
fixed = {qid: 'llm_description' for qid in qids}
oracle = {qid: max(ORDER, key=lambda kind: outcomes[(qid, kind)]['DCG'])
          for qid in qids}

selected_metrics = aggregate(qids, chosen, outcomes)
fixed_metrics = aggregate(qids, fixed, outcomes)
oracle_metrics = aggregate(qids, oracle, outcomes)
for kind in ORDER:
    observed = aggregate(qids, {qid: kind for qid in qids}, outcomes)
    assert all(math.isclose(value, manifest['metrics'][kind][metric], abs_tol=1e-12)
               for metric, value in observed.items())
assert all(math.isclose(value, manifest['metrics']['three_variant_oracle'][metric],
                        abs_tol=1e-12) for metric, value in oracle_metrics.items())

deltas = np.asarray([outcomes[(qid, chosen[qid])]['DCG'] -
                     outcomes[(qid, 'llm_description')]['DCG'] for qid in qids])
bootstrap_means = np.random.default_rng(42).choice(
    deltas, size=(10000, len(qids)), replace=True).mean(axis=1)
summary = {
    'protocol': 'frozen batch-00 ridge; first evaluation on untouched train qids 0501–1000',
    'model_weights_sha256': hashlib.sha256(WEIGHT_PATH.read_bytes()).hexdigest(),
    'qid_sha256': manifest['qid_sha256'],
    'candidate_order': ORDER,
    'heldout_qids': len(qids),
    'selected': selected_metrics,
    'fixed_description': fixed_metrics,
    'three_variant_oracle': oracle_metrics,
    'selected_type_counts': {kind: sum(chosen[qid] == kind for qid in qids)
                             for kind in ORDER},
    'paired_vs_fixed_description': {
        'mean_DCG_difference': float(deltas.mean()),
        'wins': int((deltas > 0).sum()),
        'losses': int((deltas < 0).sum()),
        'ties': int((deltas == 0).sum()),
        'bootstrap_resamples': 10000,
        'bootstrap_seed': 42,
        'bootstrap_95_percentile': np.quantile(
            bootstrap_means, [0.025, 0.975]).tolist(),
    },
}
(HELDOUT / 'heldout-batch-01-frozen-selector-metrics.json').write_text(
    json.dumps(summary, indent=2), encoding='utf-8')
with (HELDOUT / 'heldout-batch-01-frozen-selector-selections.jsonl').open(
        'w', encoding='utf-8') as out:
    for qid in qids:
        out.write(json.dumps({
            'qid': qid,
            'selected_variant': chosen[qid],
            'predictions': {kind: float(predictions[index[(qid, kind)]])
                            for kind in ORDER},
            'selected_DCG': outcomes[(qid, chosen[qid])]['DCG'],
            'fixed_description_DCG': outcomes[(qid, 'llm_description')]['DCG'],
        }) + '\n')
print('Held-out DCG: fixed', round(fixed_metrics['DCG'], 6),
      'frozen selector', round(selected_metrics['DCG'], 6),
      'oracle', round(oracle_metrics['DCG'], 6), flush=True)
print('Paired mean gain:', round(summary['paired_vs_fixed_description']['mean_DCG_difference'], 6),
      '95% interval:', summary['paired_vs_fixed_description']['bootstrap_95_percentile'],
      flush=True)
