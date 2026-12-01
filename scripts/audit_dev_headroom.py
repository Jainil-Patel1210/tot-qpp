"""Audit existing dev outcomes and prepare a reproducible common-miss review.

Reads no batch-01 outcomes. Target page content is unavailable locally, so
review packets contain query/rewrite evidence and leave causal tags unassigned.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'variants'
SOURCE = RESULTS / 'llm-rule-dev-comparison.jsonl'
BASE = 'llm_description'
ORDER = ['keywords', 'llm_keywords_normalized', BASE]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def main():
    rows = read_rows(SOURCE)
    selections = {r['qid']: r for r in read_rows(
        RESULTS / 'targeted-supervised-dev-selections.jsonl')}
    assert len(rows) == len(selections) == 500
    assert {r['qid'] for r in rows} == set(selections)
    baseline = np.array([r['DCG'][BASE] for r in rows])
    oracle = np.array([max(r['DCG'][k] for k in ORDER) for r in rows])
    selected = np.array([selections[r['qid']]['selected_DCG'] for r in rows])
    # Description wins every tie in which it is among the best candidates.
    choices = [BASE if r['DCG'][BASE] == max(r['DCG'][k] for k in ORDER)
               else max(ORDER, key=lambda k: r['DCG'][k]) for r in rows]
    assert all(r['DCG'][k] == score for r, k, score in zip(rows, choices, oracle))
    misses = [r['qid'] for r in rows if all(r['rank'][k] is None for k in ORDER)]
    assert len(misses) == 77
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rows), size=(10000, len(rows)))
    oracle_delta = oracle - baseline
    selector_delta = selected - baseline
    boot_gap = oracle_delta[indices].mean(axis=1)
    boot_gain = selector_delta[indices].mean(axis=1)
    assert (boot_gap > 0).all()
    # Resample numerator and denominator together; preserve their dependence.
    ratio_ci = np.quantile(boot_gain / boot_gap, [0.025, 0.975]).tolist()
    wins = [r['qid'] for r in rows
            if max(r['DCG'][k] for k in ORDER) > r['DCG'][BASE]]
    sample = sorted(random.Random(42).sample(sorted(misses, key=int), 25), key=int)
    summary = {
        'queries': len(rows), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'baseline': BASE, 'candidate_order': ORDER,
        'tie_rule': 'prefer fixed description when tied for best; otherwise candidate order',
        'oracle_DCG': float(oracle.mean()), 'fixed_description_DCG': float(baseline.mean()),
        'oracle_gap': float(oracle_delta.mean()),
        'oracle_gap_paired_bootstrap_95pct_CI': np.quantile(boot_gap, [0.025, 0.975]).tolist(),
        'strict_oracle_improvement_queries': len(wins),
        'description_tied_for_best_or_better': len(rows) - len(wins),
        'all_three_identical_DCG': sum(len({r['DCG'][k] for k in ORDER}) == 1 for r in rows),
        'tie_preferred_oracle_chosen_types': dict(Counter(choices)),
        'selector_vs_description': {
            'mean_DCG_difference': float(selector_delta.mean()),
            'better': int((selector_delta > 0).sum()),
            'worse': int((selector_delta < 0).sum()),
            'tie': int((selector_delta == 0).sum()),
            'gain_paired_bootstrap_95pct_CI': np.quantile(boot_gain, [0.025, 0.975]).tolist(),
            'observed_oracle_gap_fraction_captured': float(selector_delta.mean() / oracle_delta.mean()),
            'joint_paired_bootstrap_gap_fraction_95pct_CI': ratio_ci,
        },
        'description_top1000_misses': sum(r['rank'][BASE] is None for r in rows),
        'common_top1000_misses': len(misses), 'common_miss_qids': misses,
        'review_sample_seed': 42, 'review_sample_qids': sample,
        'bootstrap': {'resamples': 10000, 'seed': 42, 'unit': 'complete query'},
    }
    (RESULTS / 'dev-headroom-audit.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    queries = {r['query_id']: r['query'] for r in read_rows(ROOT / 'data/queries-dev-en.jsonl')}
    texts = {(r['qid'], r['variant']): r['text'] for r in read_rows(
        ROOT / 'data/variants/variants-llm-dev-en.jsonl')}
    rules = {(r['qid'], r['variant']): r['text'] for r in read_rows(
        ROOT / 'data/variants/variants-dev-en.jsonl')}
    folder = ROOT / 'data' / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    packet = [
        '# Common-miss review packet — 25 dev queries', '',
        'Seed 42; uniform sample without replacement from the 77 three-candidate misses.',
        'All three targets are outside the top 1,000. No batch-01 outcomes were used.', '',
        'Review query and rewrite fidelity first. A target-page mismatch or false memory',
        'requires the target page/qrels and cannot be established from query text alone.',
        'Record: observed clue loss; negation/uncertainty change; entity-type change;',
        'unsupported addition; format issue; insufficient distinctive clues; unknown.',
        'Keep hypotheses separate from confirmed observations. Multiple tags are allowed.', '',
    ]
    review_rows = []
    for qid in sample:
        packet.extend([f'## {qid}', '', '**Original query**', '', queries[qid], '',
                       '**Rule keywords**', '', rules[(qid, 'keywords')], '',
                       '**Raw LLM keywords (normalization applied during retrieval)**', '',
                       texts[(qid, 'llm_keywords')], '', '**LLM description**', '',
                       texts[(qid, BASE)], '', '**Review**: pending', '',
                       '**Target page inspection**: pending', ''])
        review_rows.append({'qid': qid, 'tags': [], 'observations': '', 'hypotheses': '',
                            'target_page_inspected': False, 'status': 'pending'})
    (folder / 'common-misses-dev-review.md').write_text('\n'.join(packet), encoding='utf-8')
    (folder / 'common-misses-dev-review.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in review_rows), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in
                     {'common_miss_qids', 'review_sample_qids'}}, indent=2))
    print('Review packet:', folder / 'common-misses-dev-review.md')


if __name__ == '__main__':
    main()
