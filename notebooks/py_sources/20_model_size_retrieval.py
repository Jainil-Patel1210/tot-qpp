# %% [markdown]
# # 20 — Paired BM25 evaluation of the model-size pilot
# Kaggle CPU, Internet on. Attach the private BM25 index Dataset and completed
# Notebook 19 output. Searches the same 100 train queries under all three
# conditions. Identical texts for the same qid share an exact search result.
# No query trimming or normalization is applied to the descriptions.
# Saves rank/metric/docid checkpoints after each batch, plus paired uncertainty.

# %%
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
ORDER = ['qwen3b_fp16_description', 'qwen3b_int8_description', 'qwen7b_int8_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']


def one(name):
    paths = list(INPUT.rglob(name))
    assert len(paths) == 1, (name, paths)
    return paths[0]


SOURCE = one('variants-model-size-pilot-train-en.jsonl')
CONFIG = one('model-size-pilot-config.json')
GEN_MANIFEST = one('model-size-pilot-manifest.json')
INDEX = one('queries-train-en.jsonl').parent
QRELS = INDEX / 'qrels-train-en.txt'
assert QRELS.is_file() and list(INDEX.glob('segments_*'))
source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert source_hash == '098797a4b504c5cfec00de592b589c4f5da5a1a56e660403b63fa6dcb846aa26'
config = json.loads(CONFIG.read_text(encoding='utf-8'))
generation = json.loads(GEN_MANIFEST.read_text(encoding='utf-8'))
assert generation['variants_sha256'] == source_hash
assert generation['config_sha256'] == hashlib.sha256(
    json.dumps(config, sort_keys=True).encode()).hexdigest()
assert [c['variant'] for c in config['conditions']] == ORDER
rows = [json.loads(line) for line in SOURCE.open(encoding='utf-8') if line.strip()]
texts = {(r['qid'], r['variant']): r['text'] for r in rows}
qids = sorted({r['qid'] for r in rows}, key=int)
assert qids == config['qids'] and len(qids) == 100
assert all(1 <= int(qid) <= 500 for qid in qids)
assert hashlib.sha256('\n'.join(qids).encode()).hexdigest() == config['qid_sha256'] == (
    'fa669c0493e80a1b16bb26f83d500b27a588953ec8feb4b335af516c1fa154f6')
assert len(rows) == len(texts) == 300
assert set(texts) == {(qid, kind) for qid in qids for kind in ORDER}
assert all(r['config_sha256'] == generation['config_sha256'] and r['text'].strip() for r in rows)
qrels = defaultdict(set)
for line in QRELS.read_text().splitlines():
    qid, _, docid, rel = line.split()
    if int(rel) > 0:
        qrels[qid].add(docid)
assert all(len(qrels[qid]) == 1 for qid in qids), 'Single-target evaluation expected'
retrieval_config = {'variants_sha256': source_hash,
                    'generation_config_sha256': generation['config_sha256'],
                    'qrels_sha256': hashlib.sha256(QRELS.read_bytes()).hexdigest(),
                    'bm25': {'k1': 0.9, 'b': 0.4, 'depth': 1000},
                    'index_documents': 6407814}
retrieval_hash = hashlib.sha256(json.dumps(retrieval_config, sort_keys=True).encode()).hexdigest()
print('Index:', INDEX, flush=True)
print('Pilot queries:', len(qids), 'condition rows:', len(rows),
      'unique qid/text searches:', len({(r['qid'], r['text']) for r in rows}), flush=True)

# %%
print('Installing retrieval dependencies...', flush=True)
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'pyserini', 'install-jdk'], check=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f'{java_home}/bin:' + os.environ['PATH']
import jnius_config
if not jnius_config.vm_running:
    jnius_config.add_options('-Xmx20g')
from pyserini.search.lucene import LuceneSearcher
searcher = LuceneSearcher(str(INDEX))
assert searcher.num_docs == 6407814
searcher.set_bm25(0.9, 0.4)
print('Index opened:', searcher.num_docs, 'documents', flush=True)

# %%
def score_rank(rank):
    return {'rank': rank, 'DCG': 1 / math.log2(rank + 1) if rank else 0.0,
            'RR': 1 / rank if rank else 0.0,
            **{f'S@{k}': float(bool(rank and rank <= k)) for k in [1, 10, 100, 1000]}}


checkpoint_path = OUT / 'model-size-pilot-retrieval-pervariant.jsonl'
prior_paths = [checkpoint_path] if checkpoint_path.is_file() else list(INPUT.rglob(checkpoint_path.name))
assert len(prior_paths) <= 1, prior_paths
outcomes = {}
if prior_paths:
    lines = prior_paths[0].read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            assert i == len(lines) - 1, 'Corrupt checkpoint before final line'
            print('Discarding incomplete final checkpoint line', flush=True)
            break
        key = (row['qid'], row['variant'])
        assert key in texts and key not in outcomes
        assert row['retrieval_config_sha256'] == retrieval_hash
        assert isinstance(row['docids'], list) and len(row['docids']) <= 1000
        assert len(set(row['docids'])) == len(row['docids'])
        rank = next((j for j, docid in enumerate(row['docids'], 1)
                     if docid in qrels[row['qid']]), None)
        assert rank == row['rank']
        assert all(math.isclose(row[m], value, abs_tol=1e-12)
                   for m, value in score_rank(rank).items() if m != 'rank')
        outcomes[key] = row
recovered = len(outcomes)
print('Recovered condition rows:', recovered, flush=True)
fallbacks = []
cache = {(qid, texts[qid, kind]): row for (qid, kind), row in outcomes.items()}
with checkpoint_path.open('w', encoding='utf-8') as f:
    for row in outcomes.values():
        f.write(json.dumps(row) + '\n')
    f.flush()
    os.fsync(f.fileno())
    for kind in ORDER:
        pending = [qid for qid in qids if (qid, kind) not in outcomes]
        print('Starting', kind, 'pending', len(pending), '/ 100', flush=True)
        for start in range(0, len(pending), 16):
            chunk = pending[start:start+16]
            uncached = [qid for qid in chunk if (qid, texts[qid, kind]) not in cache]
            hits = {}
            if uncached:
                try:
                    hits = searcher.batch_search([texts[qid, kind] for qid in uncached],
                                                 uncached, k=1000, threads=4)
                except Exception as exc:
                    print('Batch fallback to identical single queries:', str(exc)[:200], flush=True)
                    fallbacks.append({'variant': kind, 'start': start, 'error': str(exc)[:300]})
                    hits = {qid: searcher.search(texts[qid, kind], k=1000) for qid in uncached}
                assert set(hits) == set(uncached)
            for qid in chunk:
                cache_key = (qid, texts[qid, kind])
                if cache_key in cache:
                    ranked_ids = cache[cache_key]['docids']
                else:
                    ranked_ids = [hit.docid for hit in hits[qid]]
                assert len(ranked_ids) == len(set(ranked_ids)) <= 1000
                rank = next((j for j, docid in enumerate(ranked_ids, 1) if docid in qrels[qid]), None)
                row = {'qid': qid, 'variant': kind, **score_rank(rank),
                       'retrieved': len(ranked_ids), 'docids': ranked_ids,
                       'retrieval_config_sha256': retrieval_hash}
                outcomes[qid, kind] = row
                cache[cache_key] = row
                f.write(json.dumps(row) + '\n')
            f.flush()
            os.fsync(f.fileno())
            done = sum((qid, kind) in outcomes for qid in qids)
            print(kind, done, '/ 100 checkpointed', flush=True)
assert len(outcomes) == 300

# %%
aggregates = {kind: {m: sum(outcomes[qid, kind][m] for qid in qids) / 100
                     for m in METRICS} for kind in ORDER}
rng = np.random.default_rng(42)
indices = rng.integers(0, 100, size=(10000, 100))
comparisons = {}
for name, a, b in [('primary_7b_int8_vs_3b_int8', ORDER[2], ORDER[1]),
                   ('practical_7b_int8_vs_3b_fp16', ORDER[2], ORDER[0]),
                   ('precision_3b_int8_vs_3b_fp16', ORDER[1], ORDER[0])]:
    comparisons[name] = {}
    for metric in METRICS:
        delta = np.array([outcomes[qid, a][metric] - outcomes[qid, b][metric] for qid in qids])
        comparisons[name][metric] = {
            'mean_difference': float(delta.mean()),
            'paired_bootstrap_95pct_CI': np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist(),
            'better': int((delta > 0).sum()), 'worse': int((delta < 0).sum()), 'tie': int((delta == 0).sum())}
manifest = {'retrieval_config': retrieval_config, 'retrieval_config_sha256': retrieval_hash,
            'qid_sha256': config['qid_sha256'], 'qids': qids, 'queries': 100, 'rows': 300,
            'recovered_rows': recovered, 'fallbacks': fallbacks,
            'metrics': aggregates, 'paired_comparisons': comparisons,
            'bootstrap': {'seed': 42, 'resamples': 10000, 'unit': 'query'},
            'interpretation': 'Exploratory train pilot; confirm any chosen upgrade on untouched queries'}
(OUT / 'model-size-pilot-retrieval-metrics.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('Pilot metrics:', json.dumps(aggregates, indent=2), flush=True)
print('Primary DCG comparison:', json.dumps(comparisons['primary_7b_int8_vs_3b_int8']['DCG']), flush=True)
print('Saved 300 outcomes with rankings and paired metrics. Download entire output and notebook.', flush=True)
