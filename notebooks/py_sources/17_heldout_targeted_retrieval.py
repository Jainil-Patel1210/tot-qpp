# %% [markdown]
# # 17 — Retrieve the three targeted variants on untouched qids 0501–1000
# Attach the private BM25 index Dataset, Notebook 03 rule-variant output, and
# Notebook 16 LLM-variant output. Run Save & Run All on Kaggle CPU with Internet
# on. It writes outcome and ranked-doc checkpoints after every 16 queries and can recover
# a previous incomplete version by attaching its output as another Input.
# Keep Notebook 14's fitted model frozen; this notebook does not train a model.

# %%
import hashlib
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
ORDER = ['keywords', 'llm_keywords_normalized', 'llm_description']
EXPECTED_QID_SHA256 = 'f741918543427d38e146b07c402f30cadba7ad62a52667e592bbdb2e6fcf8451'

def one(name):
    matches = list(INPUT.rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

INDEX = one('queries-train-en.jsonl').parent
RULE_SOURCE = one('variants-train-en.jsonl')
LLM_SOURCE = one('variants-llm-train-batch-01-en.jsonl')
RULE_SHA256 = hashlib.sha256(RULE_SOURCE.read_bytes()).hexdigest()
LLM_SHA256 = hashlib.sha256(LLM_SOURCE.read_bytes()).hexdigest()
QRELS = INDEX / 'qrels-train-en.txt'
assert QRELS.is_file() and list(INDEX.glob('segments_*'))
print('Index:', INDEX, flush=True)
print('Rule variants:', RULE_SOURCE, flush=True)
print('LLM variants:', LLM_SOURCE, flush=True)
print('Qrels:', QRELS, flush=True)

# %%
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'pyserini', 'install-jdk'], check=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f"{java_home}/bin:" + os.environ['PATH']
import jnius_config
if not jnius_config.vm_running:
    jnius_config.add_options('-Xmx20g')
from pyserini.search.lucene import LuceneSearcher

# %%
def normalize_keywords(text):
    # Same label-free normalization as Notebooks 09 and 12.
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)?", re.sub(r'[_\-–—]+', ' ', text),
                        flags=re.UNICODE)
    seen = set()
    output = []
    for token in tokens:
        key = token.casefold()
        if key not in seen:
            output.append(token)
            seen.add(key)
        if len(output) == 35:
            break
    return ' '.join(output)

qrels = defaultdict(set)
with QRELS.open() as f:
    for line in f:
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            qrels[qid].add(docid)

variants = defaultdict(dict)
with LLM_SOURCE.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        qid, kind, text = row['qid'], row['variant'], row['text']
        assert qid in qrels and text and kind in {'llm_keywords', 'llm_description'}
        assert kind not in variants[qid]
        variants[qid][kind] = text
qids = sorted(variants, key=int)
assert len(qids) == 500 and qids[0] == '0501' and qids[-1] == '1000'
assert all(set(variants[qid]) == {'llm_keywords', 'llm_description'} for qid in qids)
qid_hash = hashlib.sha256('\n'.join(qids).encode()).hexdigest()
assert qid_hash == EXPECTED_QID_SHA256, (qid_hash, EXPECTED_QID_SHA256)
assert all(qrels[qid] for qid in qids)

rule_keywords = {}
with RULE_SOURCE.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if row['qid'] in variants and row['variant'] == 'keywords':
            assert row['qid'] not in rule_keywords and row['text']
            rule_keywords[row['qid']] = row['text']
assert set(rule_keywords) == set(qids)
for qid in qids:
    variants[qid]['keywords'] = rule_keywords[qid]
    variants[qid]['llm_keywords_normalized'] = normalize_keywords(
        variants[qid]['llm_keywords'])
    assert variants[qid]['llm_keywords_normalized']

eval_path = OUT / 'variants-targeted-batch-01-eval.jsonl'
with eval_path.open('w', encoding='utf-8') as f:
    for qid in qids:
        for kind in ORDER:
            f.write(json.dumps({'qid': qid, 'variant': kind,
                                'text': variants[qid][kind]},
                               ensure_ascii=False) + '\n')
print('Held-out queries:', len(qids), 'candidate searches:', len(qids) * len(ORDER),
      'normalized keyword changes:', sum(variants[qid]['llm_keywords'] !=
                                        variants[qid]['llm_keywords_normalized']
                                        for qid in qids), flush=True)

# %%
def score_rank(rank):
    return {
        'rank': rank,
        'DCG': 1 / math.log2(rank + 1) if rank else 0.0,
        'RR': 1 / rank if rank else 0.0,
        'S@1': float(bool(rank and rank <= 1)),
        'S@10': float(bool(rank and rank <= 10)),
        'S@100': float(bool(rank and rank <= 100)),
        'S@1000': float(bool(rank and rank <= 1000)),
    }

def score_features(scores):
    top = list(scores[:100])
    if not top:
        return {name: 0.0 for name in
                ('nqc_100', 'nqc_mean_100', 'top1', 'top10_mean', 'gap_1_10')}
    avg = mean(top)
    std = pstdev(top)
    top10 = top[:10]
    return {
        'nqc_100': std,
        'nqc_mean_100': std / max(abs(avg), 1e-9),
        'top1': top[0],
        'top10_mean': mean(top10),
        'gap_1_10': (top[0] - top10[-1]) / max(abs(top[0]), 1e-9),
    }

searcher = LuceneSearcher(str(INDEX))
assert searcher.num_docs == 6_407_814, searcher.num_docs
searcher.set_bm25(0.9, 0.4)
print('Index documents:', searcher.num_docs, flush=True)

# %%
checkpoint_path = OUT / 'heldout-targeted-batch-01-pervariant.jsonl'
ranking_path = OUT / 'heldout-targeted-batch-01-rankings.jsonl'
prior_paths = ([checkpoint_path] if checkpoint_path.is_file()
               else list(INPUT.rglob(checkpoint_path.name)))
assert len(prior_paths) <= 1, prior_paths
rows = []
if prior_paths:
    with prior_paths[0].open(encoding='utf-8') as prior:
        prior_lines = prior.read().splitlines()
        for i, line in enumerate(prior_lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                assert i == len(prior_lines) - 1, 'Corrupt checkpoint before final line'
                print('Discarding incomplete final checkpoint line', flush=True)
                break
            assert row['rule_sha256'] == RULE_SHA256
            assert row['llm_sha256'] == LLM_SHA256
            assert row['qid'] in qids and row['variant'] in ORDER
            rows.append(row)
    print('Recovered', len(rows), 'completed rows from', prior_paths[0], flush=True)
completed = {(row['qid'], row['variant']) for row in rows}
assert len(completed) == len(rows), 'Duplicate checkpoint rows'
prior_rankings = ([ranking_path] if ranking_path.is_file()
                  else list(INPUT.rglob(ranking_path.name)))
assert len(prior_rankings) <= 1, prior_rankings
ranking_rows = []
if prior_paths:
    assert len(prior_rankings) == 1, 'Attach matching ranked-doc output for recovery'
    with prior_rankings[0].open(encoding='utf-8') as prior:
        prior_lines = prior.read().splitlines()
        for i, line in enumerate(prior_lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                assert i == len(prior_lines) - 1, 'Corrupt ranking before final line'
                print('Discarding incomplete final ranking line', flush=True)
                break
            assert row['rule_sha256'] == RULE_SHA256
            assert row['llm_sha256'] == LLM_SHA256
            key = (row['qid'], row['variant'])
            if key in completed:
                assert isinstance(row['docids'], list) and len(row['docids']) <= 1000
                ranking_rows.append(row)
    ranking_keys = {(row['qid'], row['variant']) for row in ranking_rows}
    assert len(ranking_keys) == len(ranking_rows)
    missing_rankings = completed - ranking_keys
    if missing_rankings:
        print('Re-running', len(missing_rankings),
              'outcome rows without complete ranked-doc checkpoints', flush=True)
        rows = [row for row in rows if (row['qid'], row['variant']) in ranking_keys]
        completed = ranking_keys
else:
    assert not prior_rankings, 'Rankings exist without a matching outcome checkpoint'
recovered_count = len(rows)
fallbacks = []
with (checkpoint_path.open('w', encoding='utf-8') as checkpoint,
      ranking_path.open('w', encoding='utf-8') as ranking):
    for row in rows:
        checkpoint.write(json.dumps(row) + '\n')
    for row in ranking_rows:
        ranking.write(json.dumps(row) + '\n')
    ranking.flush()
    os.fsync(ranking.fileno())
    checkpoint.flush()
    os.fsync(checkpoint.fileno())
    for kind in ORDER:
        pending = [qid for qid in qids if (qid, kind) not in completed]
        print('Starting', kind, 'pending', len(pending), '/ 500', flush=True)
        for start in range(0, len(pending), 16):
            chunk = pending[start:start + 16]
            texts = [variants[qid][kind] for qid in chunk]
            try:
                hits = searcher.batch_search(texts, chunk, k=1000, threads=4)
            except Exception as exc:
                print('Batch fallback:', kind, start, str(exc)[:200], flush=True)
                fallbacks.append({'variant': kind, 'start': start,
                                  'error': str(exc)[:300]})
                hits = {}
                for qid, text in zip(chunk, texts):
                    try:
                        hits[qid] = searcher.search(text, k=1000)
                    except Exception as single_exc:
                        print('Query fallback:', kind, qid,
                              str(single_exc)[:200], flush=True)
                        fallbacks.append({'variant': kind, 'qid': qid,
                                          'error': str(single_exc)[:300]})
                        hits[qid] = searcher.search(' '.join(text.split()[:300]),
                                                    k=1000)
            assert set(hits) == set(chunk), (kind, start, set(chunk) - set(hits))
            for qid in chunk:
                ranked = hits[qid]
                rank = next((i for i, hit in enumerate(ranked, 1)
                             if hit.docid in qrels[qid]), None)
                row = {'qid': qid, 'variant': kind, **score_rank(rank),
                       'score_features': score_features(
                           [hit.score for hit in ranked[:100]]),
                       'retrieved': len(ranked),
                       'rule_sha256': RULE_SHA256,
                       'llm_sha256': LLM_SHA256}
                ranking_row = {'qid': qid, 'variant': kind,
                               'docids': [hit.docid for hit in ranked],
                               'rule_sha256': RULE_SHA256,
                               'llm_sha256': LLM_SHA256}
                rows.append(row)
                ranking_rows.append(ranking_row)
                completed.add((qid, kind))
                ranking.write(json.dumps(ranking_row) + '\n')
                checkpoint.write(json.dumps(row) + '\n')
            ranking.flush()
            os.fsync(ranking.fileno())
            checkpoint.flush()
            os.fsync(checkpoint.fileno())
            done = sum((qid, kind) in completed for qid in qids)
            if done == 16 or done % 128 == 0 or done == len(qids):
                print(kind, done, '/', len(qids), 'checkpointed', flush=True)
        print('Finished', kind, flush=True)

assert len(rows) == 1500
assert len({(row['qid'], row['variant']) for row in rows}) == 1500
assert len(ranking_rows) == 1500
assert {(row['qid'], row['variant']) for row in ranking_rows} == completed

# %%
by_qid = defaultdict(dict)
for row in rows:
    by_qid[row['qid']][row['variant']] = row
metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
aggregates = {
    kind: {metric: sum(by_qid[qid][kind][metric] for qid in qids) / len(qids)
           for metric in metrics}
    for kind in ORDER
}
aggregates['three_variant_oracle'] = {
    metric: sum(by_qid[qid][max(ORDER, key=lambda kind: by_qid[qid][kind]['DCG'])][metric]
                for qid in qids) / len(qids)
    for metric in metrics
}
manifest = {
    'batch_id': 1, 'batch_size': len(qids),
    'first_qid': qids[0], 'last_qid': qids[-1],
    'qid_sha256': qid_hash,
    'positive_qrels': sum(len(qrels[qid]) for qid in qids),
    'rule_sha256': RULE_SHA256,
    'llm_sha256': LLM_SHA256,
    'recovered_rows': recovered_count,
    'rankings_file': ranking_path.name,
    'rankings_depth': 1000,
    'candidate_order': ORDER,
    'bm25': {'k1': 0.9, 'b': 0.4, 'depth': 1000},
    'index_documents': searcher.num_docs,
    'normalization': 'same as Notebook 09: split underscores/dashes, deduplicate, cap 35',
    'fallbacks': fallbacks,
    'metrics': aggregates,
}
(OUT / 'heldout-targeted-batch-01-manifest.json').write_text(json.dumps(manifest, indent=2))
print('Held-out candidate DCG:', json.dumps({kind: round(value['DCG'], 4)
                                            for kind, value in aggregates.items()}), flush=True)
print('Saved evaluation texts, 1,500 outcomes, ranked-doc lists, and manifest', flush=True)
