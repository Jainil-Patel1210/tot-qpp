"""Secondary held-out comparison: fixed equal-weight RRF, k=60.

No parameter tuning. First record Notebook 18's primary frozen evaluation.
Single relevant target per qid is confirmed by Notebook 17; infer its ID from
any positive relevance rank. For common misses no target can occur in fusion.
"""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / 'results/heldout'
RUNS = ROOT / 'runs/heldout'
ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def rank_metrics(rank):
    return {'rank': rank, 'DCG': 1 / math.log2(rank + 1) if rank else 0,
            'RR': 1 / rank if rank else 0,
            **{f'S@{k}': float(bool(rank and rank <= k)) for k in [1, 10, 100, 1000]}}


def main():
    primary = json.loads((HELD / 'heldout-batch-01-frozen-selector-metrics.json').read_text(encoding='utf-8'))
    manifest = json.loads((HELD / 'heldout-targeted-batch-01-manifest.json').read_text(encoding='utf-8'))
    assert manifest['positive_qrels'] == primary['heldout_qids'] == 500
    rank_path = RUNS / 'heldout-targeted-batch-01-rankings.jsonl'
    validation = json.loads((HELD / 'heldout-batch-01-ingestion-validation.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(rank_path.read_bytes()).hexdigest() == validation['rankings_sha256']
    ranked = {(r['qid'], r['variant']): r['docids'] for r in rows(rank_path)}
    outcomes = {(r['qid'], r['variant']): r for r in rows(HELD / 'heldout-targeted-batch-01-pervariant.jsonl')}
    decisions = {r['qid']: r for r in rows(HELD / 'heldout-batch-01-frozen-selector-selections.jsonl')}
    qids = sorted(decisions, key=int)
    assert len(qids) == 500 and set(ranked) == set(outcomes) == {(q, k) for q in qids for k in ORDER}
    targets = {}
    for q in qids:
        for k in ORDER:
            rank = outcomes[q, k]['rank']
            if rank:
                docid = ranked[q, k][rank - 1]
                assert q not in targets or targets[q] == docid
                targets[q] = docid
    fused = {}
    with (RUNS / 'heldout-batch-01-rrf-rankings.jsonl').open('w', encoding='utf-8') as f:
        for q in qids:
            scores = defaultdict(float)
            for k in ORDER:
                ids = ranked[q, k]
                assert len(ids) == len(set(ids)) <= 1000
                for rank, docid in enumerate(ids, 1):
                    scores[docid] += 1 / (60 + rank)
            # A deterministic label-free tie convention, fixed before this execution.
            ids = sorted(scores, key=lambda d: (-scores[d], d))[:1000]
            target = targets.get(q)
            rank = ids.index(target) + 1 if target in ids else None
            fused[q] = {'qid': q, **rank_metrics(rank)}
            f.write(json.dumps({'qid': q, 'docids': ids}) + '\n')
    systems = {'fixed_description': {q: outcomes[q, 'llm_description'] for q in qids},
               'fixed_keywords': {q: outcomes[q, 'keywords'] for q in qids},
               'fixed_llm_keywords_normalized': {q: outcomes[q, 'llm_keywords_normalized'] for q in qids},
               'frozen_selector': {q: outcomes[q, decisions[q]['selected_variant']] for q in qids},
               'fixed_rrf': fused}
    metrics = {s: {m: sum(v[q][m] for q in qids) / 500 for m in METRICS} for s, v in systems.items()}
    assert all(math.isclose(metrics['frozen_selector'][m], primary['selected'][m], abs_tol=1e-12) for m in METRICS)
    indices = np.random.default_rng(42).integers(0, 500, size=(10000, 500))
    comparisons = {}
    for a, b in [('fixed_rrf', 'fixed_description'), ('fixed_rrf', 'frozen_selector'),
                 ('fixed_rrf', 'fixed_llm_keywords_normalized'),
                 ('frozen_selector', 'fixed_llm_keywords_normalized'),
                 ('fixed_llm_keywords_normalized', 'fixed_description')]:
        comparison = {}
        for metric in METRICS:
            delta = np.array([systems[a][q][metric] - systems[b][q][metric] for q in qids])
            comparison[metric] = {
                'mean_difference': float(delta.mean()),
                'paired_bootstrap_95pct_CI': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
                'wins': int((delta > 0).sum()), 'losses': int((delta < 0).sum()), 'ties': int((delta == 0).sum())}
        comparisons[a + '_vs_' + b] = comparison
    summary = {'protocol': 'secondary equal-weight RRF k=60 predeclared before batch-01 labels; no tuning',
               'rank_ties': 'descending float RRF score, then lexicographic document ID',
               'primary_result_recorded_first': True, 'qids': 500, 'k': 60, 'depth': 1000,
               'candidate_order': ORDER, 'metrics': metrics, 'paired_comparisons': comparisons,
               'union_hits': len(targets), 'union_S@1000_ceiling': len(targets) / 500,
               'bootstrap': {'resamples': 10000, 'seed': 42, 'unit': 'query'},
               'interpretation': 'Unadjusted secondary intervals. Fixed normalized keywords is the best fixed type observed on this batch, not a newly preregistered primary baseline.',
               'ranking_source_sha256': validation['rankings_sha256'],
               'target_labels': 'Derived from validated single-target ranks; all-common misses stay missing in fusion.'}
    (HELD / 'heldout-batch-01-rrf-metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (HELD / 'heldout-batch-01-rrf-perquery.jsonl').write_text(
        ''.join(json.dumps(fused[q]) + '\n' for q in qids), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    for name, comparison in comparisons.items():
        print(name, json.dumps(comparison['DCG']))


if __name__ == '__main__':
    main()
