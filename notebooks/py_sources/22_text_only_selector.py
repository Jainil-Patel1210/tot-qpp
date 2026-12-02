"""Local exploratory pre-retrieval selector; reads only batch-00 train labels.

Fixed ridge alpha=10, five qid-group folds, no tuning on dev/batch-01 outcomes.
At inference all candidate rewrites are required, but only one BM25 search.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
TIE_ORDER = ['llm_description', 'llm_keywords_normalized', 'keywords']
FEATURES = ['word_count', 'distinct_count', 'distinct_fraction', 'digit_fraction',
            'capitalized_fraction', 'hedge_fraction', 'negation_fraction',
            'entity_type_cue_fraction', 'original_overlap_fraction',
            'original_term_recall', 'original_digit_recall', 'compression_ratio']
HEDGES = {'maybe', 'perhaps', 'probably', 'possibly', 'think', 'guess', 'seem', 'seems', 'around', 'roughly'}
NEGATIONS = {'not', 'no', 'never', 'without', 'except', 'neither', 'nor', "isn't", "wasn't", "don't"}
TYPE_CUES = {'film', 'movie', 'book', 'novel', 'song', 'music', 'band', 'singer', 'actor',
             'actress', 'person', 'city', 'country', 'building', 'place', 'game', 'series',
             'show', 'cartoon', 'computer', 'software', 'machine', 'concept'}


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def tokens(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", text, flags=re.UNICODE)


def text_features(text, original):
    words = tokens(text)
    source = tokens(original)
    lower = [w.casefold() for w in words]
    unique = set(lower)
    original_set = {w.casefold() for w in source}
    original_digits = {w for w in original_set if any(c.isdigit() for c in w)}
    n = max(len(words), 1)
    return [len(words), len(unique), len(unique)/n,
            sum(any(c.isdigit() for c in w) for w in words)/n,
            sum(w[:1].isupper() for w in words)/n,
            sum(w in HEDGES for w in lower)/n,
            sum(w in NEGATIONS for w in lower)/n,
            sum(w in TYPE_CUES for w in lower)/n,
            len(unique & original_set)/max(len(unique), 1),
            len(unique & original_set)/max(len(original_set), 1),
            len(unique & original_digits)/max(len(original_digits), 1),
            len(words)/max(len(source), 1)]


def matrix(qids, texts):
    vectors = []
    for q in qids:
        base = {k: np.array(text_features(texts[q, k], texts[q, 'original'])) for k in ORDER}
        center = np.mean(list(base.values()), axis=0)
        for k in ORDER:
            vectors.append([float(k == candidate) for candidate in ORDER] +
                           base[k].tolist() + (base[k]-center).tolist())
    result = np.asarray(vectors)
    assert np.isfinite(result).all()
    return result


def choose(qids, predictions):
    scores = {(q, k): predictions[i*3+j] for i, q in enumerate(qids) for j, k in enumerate(ORDER)}
    return {q: max(TIE_ORDER, key=lambda k: scores[q, k]) for q in qids}


def main():
    train = ROOT / 'results/train'
    paths = [train / 'train-rule-batch-00-pervariant.jsonl',
             train / 'train-llm-batch-00-pervariant.jsonl',
             ROOT / 'data/variants/variants-train-en.jsonl',
             ROOT / 'data/variants/variants-llm-train-batch-00-eval.jsonl']
    label_rows = [r for p in paths[:2] for r in jsonl(p) if r['variant'] in ORDER]
    outcomes = {(r['qid'], r['variant']): r for r in label_rows}
    qids = [f'{i:04d}' for i in range(1, 501)]
    assert len(label_rows) == len(outcomes) == 1500
    assert set(outcomes) == {(q, k) for q in qids for k in ORDER}
    texts = {(r['qid'], r['variant']): r['text'] for p in paths[2:] for r in jsonl(p)}
    X = matrix(qids, texts)
    y = np.array([outcomes[q, k]['DCG'] for q in qids for k in ORDER])
    groups = np.repeat(qids, 3)
    oof = np.full(len(y), np.nan)
    folds = []
    def model():
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    for number, (fit, held) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
        assert set(groups[fit]).isdisjoint(groups[held])
        fitted = model().fit(X[fit], y[fit])
        oof[held] = fitted.predict(X[held])
        folds.append({'fold': number, 'fit_qids': len(set(groups[fit])),
                      'heldout_qids': sorted(set(groups[held]), key=int)})
    assert np.isfinite(oof).all()
    selected = choose(qids, oof)
    metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
    aggregate = {name: {m: sum(outcomes[q, choices[q]][m] for q in qids)/500 for m in metrics}
                 for name, choices in [('text_only_oof', selected),
                                       ('fixed_description', {q: 'llm_description' for q in qids})]}
    delta = np.array([outcomes[q, selected[q]]['DCG'] - outcomes[q, 'llm_description']['DCG'] for q in qids])
    boots = np.random.default_rng(42).choice(delta, size=(10000, 500), replace=True).mean(axis=1)
    summary = {'protocol': 'exploratory fixed ridge alpha10; five grouped train folds; text features only',
               'training_qids': 500, 'feature_count': X.shape[1], 'metrics': aggregate,
               'selected_type_counts': dict(Counter(selected.values())),
               'paired_DCG': {'mean_difference': float(delta.mean()),
                              'paired_bootstrap_95pct_CI': np.quantile(boots, [.025, .975]).tolist(),
                              'wins': int((delta > 0).sum()), 'losses': int((delta < 0).sum()),
                              'ties': int((delta == 0).sum()), 'resamples': 10000, 'seed': 42},
               'folds': folds,
               'inference_cost': 'Generate all three rewrites; text features; one BM25 search. No retrieved scores.',
               'limitations': 'Exploratory feature design using familiar train collection; interval conditions on fitted folds. Fresh validation is required. No dev, batch-01, or fresh-query outcomes read.'}
    (train / 'text-only-selector-train-cv-metrics.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    (train / 'text-only-selector-train-cv-selections.jsonl').write_text(''.join(json.dumps({
        'qid': q, 'selected_variant': selected[q], 'selected_DCG': outcomes[q, selected[q]]['DCG'],
        'fixed_DCG': outcomes[q, 'llm_description']['DCG']})+'\n' for q in qids), encoding='utf-8')
    fitted = model().fit(X, y)
    scaler = fitted.named_steps['standardscaler']
    ridge = fitted.named_steps['ridge']
    names = [f'variant_is_{k}' for k in ORDER] + FEATURES + [f'centered_{f}' for f in FEATURES]
    assert len(names) == X.shape[1] == len(ridge.coef_)
    reconstructed = ((X-scaler.mean_)/scaler.scale_) @ ridge.coef_ + ridge.intercept_
    assert np.allclose(reconstructed, fitted.predict(X), atol=1e-12)
    weights = {'model': 'ridge', 'alpha': 10.0, 'feature_names': names, 'candidate_order': ORDER,
               'tie_order': TIE_ORDER, 'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
               'coefficients': ridge.coef_.tolist(), 'intercept': float(ridge.intercept_),
               'sklearn_version': sklearn.__version__,
               'training_qid_sha256': hashlib.sha256('\n'.join(qids).encode()).hexdigest(),
               'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'status': 'candidate for future validation; not substituted for frozen post-retrieval model'}
    (ROOT / 'results/models/text-only-ridge-weights.json').write_text(json.dumps(weights, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='folds'}, indent=2))


if __name__ == '__main__':
    main()
