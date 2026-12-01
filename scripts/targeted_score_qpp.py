"""Predefined score-only QPP selectors on rule keywords plus two LLM variants.

This is a dev-only exploratory evaluation, not model fitting or a held-out
claim. Every method is reported separately against fixed LLM description.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from totqpp.qpp.score import score_features

FOLDER = ROOT / 'results' / 'variants'
ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

rule = {row['qid']: row for row in jsonl(FOLDER / 'rule-variant-dev-perquery.jsonl')}
llm = {(row['qid'], row['variant']): row
       for row in jsonl(FOLDER / 'llm-variant-dev-pervariant.jsonl')}
qids = sorted(rule, key=int)
assert len(qids) == 500

scores = defaultdict(list)
with (FOLDER / 'keywords-dev.run').open() as f:
    for line in f:
        qid, _, _docid, rank, value, _tag = line.split()
        if int(rank) <= 100:
            scores[qid].append((int(rank), float(value)))
assert set(scores) == set(qids)

features = {}
outcomes = {}
for qid in qids:
    features[(qid, 'keywords')] = score_features(
        [value for _, value in sorted(scores[qid])])
    outcomes[(qid, 'keywords')] = rule[qid]['variants']['keywords']
    for kind in ORDER[1:]:
        features[(qid, kind)] = llm[(qid, kind)]['score_features']
        outcomes[(qid, kind)] = llm[(qid, kind)]

methods = list(features[(qids[0], ORDER[0])])
def aggregate(chosen):
    return {metric: sum(outcomes[(qid, chosen[qid])][metric] for qid in qids) / 500
            for metric in METRICS}

results = {}
selections = []
for method in methods:
    chosen = {qid: max(ORDER, key=lambda kind: features[(qid, kind)][method])
              for qid in qids}
    results[method] = {
        **aggregate(chosen),
        'chosen_types': dict(Counter(chosen.values())),
    }
    for qid in qids:
        kind = chosen[qid]
        selections.append({'qid': qid, 'method': method, 'variant': kind,
                           'prediction': features[(qid, kind)][method],
                           'DCG': outcomes[(qid, kind)]['DCG']})

oracle = {qid: max(ORDER, key=lambda kind: outcomes[(qid, kind)]['DCG'])
          for qid in qids}
summary = {
    'queries': 500,
    'candidate_order': ORDER,
    'tie_order': ORDER,
    'fixed_llm_description': aggregate({qid: 'llm_description' for qid in qids}),
    'targeted_oracle': aggregate(oracle),
    'methods': results,
}
(FOLDER / 'targeted-score-qpp-dev-metrics.json').write_text(json.dumps(summary, indent=2))
with (FOLDER / 'targeted-score-qpp-dev-selections.jsonl').open('w') as f:
    for row in selections:
        f.write(json.dumps(row) + '\n')
print('Fixed description:', round(summary['fixed_llm_description']['DCG'], 4),
      'oracle:', round(summary['targeted_oracle']['DCG'], 4))
print('Score-only QPP:', {name: round(value['DCG'], 4)
                          for name, value in results.items()})
