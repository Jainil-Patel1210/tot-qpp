"""Validate Notebook 09 and compare LLM candidates with rule baselines on dev."""

import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'results' / 'variants'
ORDER = ['original', 'clean', 'keywords', 'salient_sentences',
         'llm_keywords_raw', 'llm_keywords_normalized', 'llm_description']
LLM = ORDER[4:]
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

rule = {row['qid']: row for row in jsonl(FOLDER / 'rule-variant-dev-perquery.jsonl')}
llm_rows = jsonl(FOLDER / 'llm-variant-dev-pervariant.jsonl')
llm = {(row['qid'], row['variant']): row for row in llm_rows}
reported = json.loads((FOLDER / 'llm-variant-dev-metrics.json').read_text())
qids = sorted(rule, key=int)
assert len(qids) == 500 and len(llm_rows) == len(llm) == 1500
assert set(llm) == {(qid, kind) for qid in qids for kind in LLM}
assert reported['queries'] == 500 and reported['candidate_order'] == LLM
assert not reported['fallbacks']
assert all(0 <= row['retrieved'] <= 1000 for row in llm_rows)
assert all(1 <= row['rank'] <= 1000 if row['rank'] is not None else True
           for row in llm_rows)
assert all(math.isfinite(value) for row in llm_rows
           for value in row['score_features'].values())
assert all(math.isclose(row['DCG'], 1 / math.log2(row['rank'] + 1)
                        if row['rank'] else 0.0)
           for row in llm_rows)

outcomes = {}
for qid in qids:
    for kind in ORDER[:4]:
        outcomes[(qid, kind)] = rule[qid]['variants'][kind]
    for kind in LLM:
        outcomes[(qid, kind)] = llm[(qid, kind)]

def aggregate(chosen):
    return {metric: sum(outcomes[(qid, chosen[qid])][metric] for qid in qids) / 500
            for metric in METRICS}

def fixed(kind):
    return {qid: kind for qid in qids}

def oracle(candidates):
    return {qid: max(candidates, key=lambda kind: outcomes[(qid, kind)]['DCG'])
            for qid in qids}

for kind in LLM:
    actual = aggregate(fixed(kind))
    assert all(math.isclose(actual[metric], reported['metrics'][kind][metric])
               for metric in METRICS)
llm_oracle = oracle(LLM)
assert all(math.isclose(aggregate(llm_oracle)[metric],
                        reported['metrics']['llm_oracle'][metric])
           for metric in METRICS)

def compare(a, b):
    deltas = [outcomes[(qid, a)]['DCG'] - outcomes[(qid, b)]['DCG'] for qid in qids]
    rng = random.Random(42)
    boots = sorted(sum(rng.choice(deltas) for _ in qids) / 500
                   for _ in range(10000))
    return {
        'mean_DCG_difference': sum(deltas) / 500,
        'better_queries': sum(delta > 0 for delta in deltas),
        'worse_queries': sum(delta < 0 for delta in deltas),
        'tied_queries': sum(delta == 0 for delta in deltas),
        'paired_bootstrap_95pct_CI': [boots[249], boots[9749]],
    }

combined_oracle = oracle(ORDER)
targeted_candidates = ['keywords', 'llm_keywords_normalized', 'llm_description']
targeted_oracle = oracle(targeted_candidates)
summary = {
    'queries': len(qids),
    'tie_order': ORDER,
    'fixed': {kind: aggregate(fixed(kind)) for kind in ORDER},
    'retrieved_fewer_than_1000': {
        kind: sum(row['retrieved'] < 1000 for row in llm_rows
                  if row['variant'] == kind)
        for kind in LLM
    },
    'llm_only_oracle': aggregate(llm_oracle),
    'targeted_candidates': targeted_candidates,
    'targeted_oracle': aggregate(targeted_oracle),
    'targeted_oracle_chosen_types': dict(Counter(targeted_oracle.values())),
    'combined_oracle': aggregate(combined_oracle),
    'combined_oracle_chosen_types': dict(Counter(combined_oracle.values())),
    'paired_comparisons': {
        'llm_description_vs_rule_keywords': compare('llm_description', 'keywords'),
        'normalized_vs_raw_llm_keywords': compare('llm_keywords_normalized',
                                                  'llm_keywords_raw'),
        'llm_description_vs_normalized_keywords': compare('llm_description',
                                                         'llm_keywords_normalized'),
    },
}
(FOLDER / 'llm-rule-dev-comparison.json').write_text(json.dumps(summary, indent=2))
with (FOLDER / 'llm-rule-dev-comparison.jsonl').open('w') as f:
    for qid in qids:
        f.write(json.dumps({
            'qid': qid,
            'DCG': {kind: outcomes[(qid, kind)]['DCG'] for kind in ORDER},
            'rank': {kind: outcomes[(qid, kind)]['rank'] for kind in ORDER},
            'combined_oracle_variant': combined_oracle[qid],
        }) + '\n')
print('Validated 1,500 LLM retrieval rows, reported metrics, and all qids')
print('DCG:', {kind: round(summary['fixed'][kind]['DCG'], 4) for kind in ORDER})
print('Combined oracle DCG:', round(summary['combined_oracle']['DCG'], 4))
print('Targeted oracle DCG:', round(summary['targeted_oracle']['DCG'], 4))
print('Paired comparisons:', json.dumps(summary['paired_comparisons'], indent=2))
