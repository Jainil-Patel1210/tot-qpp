# %% [markdown]
# # 21 — Semantic reranking of RRF's top 100 pages (exploratory)
# Kaggle GPU, Internet on. Attach the private BM25 index Dataset and the
# completed Notebook 17 output. No new BM25 searches or training are performed.
# A fixed MS MARCO cross-encoder scores each concise LLM description against
# the title/lead text of each top-100 RRF page. It reorders those 100 pages;
# positions 101–1000 stay unchanged. This preserves Success@100 and @1000.
# This batch has already been evaluated: any result here is exploratory and
# must be confirmed on unused qids 1001–1500 before claiming generalization.

# %%
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
assert torch.cuda.is_available(), 'Select a GPU for this run'
DEVICE = 'cuda:0'
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')


def one(name):
    paths = list(INPUT.rglob(name))
    assert len(paths) == 1, (name, paths)
    return paths[0]


TRAIN_SOURCE = one('queries-train-en.jsonl')
INDEX = TRAIN_SOURCE.parent
RANK_SOURCE = one('heldout-targeted-batch-01-rankings.jsonl')
TEXT_SOURCE = one('variants-targeted-batch-01-eval.jsonl')
RETRIEVAL_MANIFEST = one('heldout-targeted-batch-01-manifest.json')
assert list(INDEX.glob('segments_*'))
rank_hash = hashlib.sha256(RANK_SOURCE.read_bytes()).hexdigest()
assert rank_hash == '81ac5c5c7909f6c796e845aee030b6ce180aa9c736eedb94991033a2d7a101bd'
order = ['keywords', 'llm_keywords_normalized', 'llm_description']
qids = [f'{i:04d}' for i in range(501, 1001)]
rank_rows = [json.loads(line) for line in RANK_SOURCE.open(encoding='utf-8') if line.strip()]
ranked = {(r['qid'], r['variant']): r['docids'] for r in rank_rows}
assert len(rank_rows) == len(ranked) == 1500
assert set(ranked) == {(q, k) for q in qids for k in order}
retrieval_manifest = json.loads(RETRIEVAL_MANIFEST.read_text(encoding='utf-8'))
assert retrieval_manifest['qid_sha256'] == hashlib.sha256('\n'.join(qids).encode()).hexdigest()
for row in rank_rows:
    assert row['rule_sha256'] == retrieval_manifest['rule_sha256']
    assert row['llm_sha256'] == retrieval_manifest['llm_sha256']
    assert len(row['docids']) == len(set(row['docids'])) <= 1000
texts = {(r['qid'], r['variant']): r['text'] for r in
         [json.loads(line) for line in TEXT_SOURCE.open(encoding='utf-8') if line.strip()]}
assert set(texts) == set(ranked)
baseline = {}
for qid in qids:
    scores = defaultdict(float)
    for kind in order:
        for rank, docid in enumerate(ranked[qid, kind], 1):
            scores[docid] += 1 / (60 + rank)
    baseline[qid] = sorted(scores, key=lambda d: (-scores[d], d))[:1000]
    assert len(baseline[qid]) == 1000
config = {
    'experiment': 'rrf-top100-minilm-v1-exploratory',
    'model': 'cross-encoder/ms-marco-MiniLM-L6-v2',
    'revision': '233902d25c440f23af6f7d6e94d2946bac0bee0a',
    'query': 'unchanged concise llm_description from Notebook 16/17',
    'document': 'stored contents: title then body; leading text fitting model token budget',
    'rrf': {'k': 60, 'weights': [1, 1, 1], 'tie_rule': 'score descending then docid'},
    'rerank_depth': 100, 'output_depth': 1000, 'max_pair_tokens': 512,
    'batch_size': 32, 'precision': 'float32', 'truncation': 'only_second (document)',
    'score': 'raw single-label logit; descending; RRF position breaks score ties',
    'rankings_sha256': rank_hash,
    'texts_sha256': hashlib.sha256(TEXT_SOURCE.read_bytes()).hexdigest(),
    'train_source_sha256': hashlib.sha256(TRAIN_SOURCE.read_bytes()).hexdigest(),
    'index_documents': 6407814, 'qid_sha256': retrieval_manifest['qid_sha256'],
    'confirmation_reserved_qids': '1001–1500; no labels from those qids read here',
}
config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
(OUT / 'rrf-reranker-config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('500 queries; top 100 pages each; 50,000 pairs; no new BM25 searches', flush=True)

# %%
print('Installing dependencies...', flush=True)
# Pin the reader and Transformers together: capping Transformers at v4 lets
# pip choose an older Pyserini/Lucene that cannot read this index's format.
subprocess.run(['python', '-m', 'pip', 'install', '-q',
                'pyserini==2.5.0', 'install-jdk', 'transformers==5.25.0',
                'huggingface-hub==2.5.0', 'tokenizers==0.23.3', 'safetensors==0.8.0'], check=True)
assert version('pyserini') == '2.5.0' and version('transformers') == '5.25.0'
print('Pinned packages: Pyserini', version('pyserini'),
      'Transformers', version('transformers'), flush=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f'{java_home}/bin:' + os.environ['PATH']
import importlib.util
pyserini_root = Path(importlib.util.find_spec('pyserini').origin).parent
bundled_jars = pyserini_root / 'resources' / 'jars'
assert list(bundled_jars.glob('anserini-*.jar')), bundled_jars
os.environ['ANSERINI_CLASSPATH'] = str(bundled_jars)
import jnius_config
assert not jnius_config.vm_running, 'Start a fresh Save & Run All version so the pinned Java library is loaded'
jnius_config.add_options('-Xmx12g')
# Only read stored pages: importing the search package can initialize unrelated
# optional encoders (including an OpenAI client) in some Pyserini releases.
from pyserini.index.lucene import LuceneIndexReader
from pyserini.pyclass import autoclass
lucene_version = str(autoclass('org.apache.lucene.util.Version').LATEST.toString())
print('Loaded Lucene:', lucene_version, 'from', bundled_jars, flush=True)
assert tuple(map(int, lucene_version.split('.')[:2])) >= (10, 4), 'Lucene reader is too old for this index'
index_reader = LuceneIndexReader(str(INDEX))
assert int(index_reader.reader.numDocs()) == config['index_documents']
probe_id = baseline[qids[0]][0]
probe = index_reader.doc(probe_id)
assert probe is not None and probe.raw(), 'Index must contain stored raw documents'
print('Stored-page access ready; no external embedding API is used', flush=True)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
def load_pinned_reranker(model_id, revision, device, cache_dir):
    # Verify the public Hub snapshot, not a private Transformers config field.
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(
        repo_id=model_id, revision=revision, cache_dir=str(cache_dir),
        allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                        'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt']))
    assert snapshot.name == revision, ('Unexpected snapshot revision', snapshot)
    for name in ['config.json', 'model.safetensors', 'tokenizer.json']:
        assert (snapshot / name).is_file(), ('Missing pinned model file', name)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(snapshot), local_files_only=True, dtype=torch.float32).to(device).eval()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.iterdir() if p.is_file()}
    return tokenizer, model, {'resolved_revision': snapshot.name, 'files_sha256': hashes}


def score_documents(query, docs, tokenizer, model, device, max_tokens):
    lengths = tokenizer([query] * len(docs), docs, add_special_tokens=True,
                        truncation=False, return_length=True, verbose=False)['length']
    truncated_pairs = sum(n > max_tokens for n in lengths)
    features = tokenizer([query] * len(docs), docs, padding=True, truncation='only_second',
                         max_length=max_tokens, return_tensors='pt').to(device)
    with torch.inference_mode():
        logits = model(**features).logits
    assert logits.ndim == 2 and tuple(logits.shape) == (len(docs), 1), logits.shape
    scores = logits[:, 0].float().cpu().tolist()
    assert all(math.isfinite(v) for v in scores), 'Nonfinite reranker scores'
    return scores, truncated_pairs


tokenizer, model, model_snapshot = load_pinned_reranker(
    config['model'], config['revision'], DEVICE, Path('/tmp/rrf21-hf-cache'))
print('Index and reranker ready:', config['model'], config['revision'], flush=True)
# Exercise real tokenization, page access and GPU inference before the long run.
smoke_query = texts[qids[0], 'llm_description']
smoke_docs = [json.loads(index_reader.doc(d).raw())['contents'] for d in baseline[qids[0]][:2]]
smoke_scores, _ = score_documents(smoke_query, smoke_docs, tokenizer, model, DEVICE,
                                 config['max_pair_tokens'])
preflight = {'passed': True, 'pairs_scored': 2, 'scores': smoke_scores,
             'model_snapshot': model_snapshot, 'lucene_version': lucene_version,
             'packages': {p: version(p) for p in ['torch', 'transformers', 'pyserini']}}
(OUT / 'rrf-reranker-preflight.json').write_text(json.dumps(preflight, indent=2), encoding='utf-8')
print('GPU preflight passed: stored pages, pinned model, tokenizer and finite scores', flush=True)

# %%
checkpoint = OUT / 'rrf-reranker-checkpoint.jsonl'
prior_paths = [checkpoint] if checkpoint.is_file() else list(INPUT.rglob(checkpoint.name))
assert len(prior_paths) <= 1, prior_paths
completed = {}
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
        qid = row['qid']
        assert qid in baseline and qid not in completed and row['config_sha256'] == config_hash
        assert len(row['reranked_docids']) == len(set(row['reranked_docids'])) == 100
        assert set(row['reranked_docids']) == set(baseline[qid][:100])
        assert len(row['scores_in_rrf_order']) == 100
        assert all(math.isfinite(v) for v in row['scores_in_rrf_order'])
        expected = sorted(range(100), key=lambda j: (-row['scores_in_rrf_order'][j], j))
        assert row['reranked_docids'] == [baseline[qid][j] for j in expected]
        completed[qid] = row
recovered = len(completed)
print('Recovered:', recovered, '/ 500 queries', flush=True)
started = time.time()
with checkpoint.open('w', encoding='utf-8') as f:
    for qid in sorted(completed, key=int):
        f.write(json.dumps(completed[qid]) + '\n')
    f.flush()
    os.fsync(f.fileno())
    for qid in qids:
        if qid in completed:
            continue
        ids = baseline[qid][:100]
        query = texts[qid, 'llm_description']
        assert len(tokenizer.encode(query, add_special_tokens=False)) < 200, 'Unexpectedly long description'
        doc_texts = []
        for docid in ids:
            doc = index_reader.doc(docid)
            assert doc is not None, ('Missing stored document', docid)
            raw = doc.raw()
            assert raw, 'Index must contain stored raw documents'
            obj = json.loads(raw)
            assert str(obj['id']) == docid and obj['contents'].strip(), docid
            doc_texts.append(obj['contents'])
        score_list = []
        truncated_pairs = 0
        for start in range(0, 100, config['batch_size']):
            docs = doc_texts[start:start + config['batch_size']]
            logits, truncated = score_documents(query, docs, tokenizer, model, DEVICE,
                                                config['max_pair_tokens'])
            truncated_pairs += truncated
            score_list.extend(logits)
        permutation = sorted(range(100), key=lambda j: (-score_list[j], j))
        row = {'qid': qid, 'config_sha256': config_hash,
               'reranked_docids': [ids[j] for j in permutation],
               'scores_in_rrf_order': score_list, 'truncated_pairs': truncated_pairs,
               'document_texts_sha256': hashlib.sha256(json.dumps(doc_texts, ensure_ascii=False).encode()).hexdigest()}
        completed[qid] = row
        f.write(json.dumps(row) + '\n')
        f.flush()
        os.fsync(f.fileno())
        if len(completed) == 1 or len(completed) % 10 == 0 or len(completed) == 500:
            print('Reranked', len(completed), '/ 500; elapsed',
                  round((time.time()-started)/60, 1), 'min; checkpoint saved', flush=True)
assert len(completed) == 500

# %%
# Relevance labels are read only now, after all model scores have been saved.
qrels = defaultdict(set)
for line in (INDEX / 'qrels-train-en.txt').read_text().splitlines():
    qid, _, docid, rel = line.split()
    if int(rel) > 0:
        qrels[qid].add(docid)
assert all(len(qrels[qid]) == 1 for qid in qids)


def metrics_for_ids(qid, ids):
    rank = next((j for j, d in enumerate(ids, 1) if d in qrels[qid]), None)
    return {'rank': rank, 'DCG': 1 / math.log2(rank + 1) if rank else 0,
            'RR': 1 / rank if rank else 0,
            **{f'S@{k}': float(bool(rank and rank <= k)) for k in [1, 10, 100, 1000]}}


results = []
with (OUT / 'rrf-reranker-rankings.jsonl').open('w', encoding='utf-8') as f:
    for qid in qids:
        ids = completed[qid]['reranked_docids'] + baseline[qid][100:]
        assert len(ids) == len(set(ids)) == 1000 and set(ids) == set(baseline[qid])
        before = metrics_for_ids(qid, baseline[qid])
        after = metrics_for_ids(qid, ids)
        assert before['S@100'] == after['S@100'] and before['S@1000'] == after['S@1000']
        results.append({'qid': qid, 'rrf': before, 'reranked': after})
        f.write(json.dumps({'qid': qid, 'docids': ids}) + '\n')
metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
aggregate = {system: {m: sum(r[system][m] for r in results)/500 for m in metrics}
             for system in ['rrf', 'reranked']}
indices = np.random.default_rng(42).integers(0, 500, size=(10000, 500))
paired = {}
for metric in metrics:
    delta = np.array([r['reranked'][metric] - r['rrf'][metric] for r in results])
    paired[metric] = {'mean_difference': float(delta.mean()),
                      'paired_bootstrap_95pct_CI': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
                      'wins': int((delta > 0).sum()), 'losses': int((delta < 0).sum()), 'ties': int((delta == 0).sum())}
manifest = {'config_sha256': config_hash, 'qids': 500, 'pairs': 50000,
            'recovered_queries': recovered, 'elapsed_minutes_this_run': round((time.time()-started)/60, 2),
            'truncated_pairs': sum(r['truncated_pairs'] for r in completed.values()),
            'metrics': aggregate, 'paired_vs_rrf': paired,
            'bootstrap': {'resamples': 10000, 'seed': 42, 'unit': 'query'},
            'packages': {p: version(p) for p in ['torch', 'transformers', 'pyserini']},
            'python': platform.python_version(), 'device': DEVICE,
            'gpu': torch.cuda.get_device_name(0) if DEVICE.startswith('cuda') else None,
            'lucene_version': lucene_version,
            'model_snapshot': model_snapshot,
            'interpretation': 'Exploratory on batch 01; model trained on MS MARCO, no ToT fine-tuning; fresh confirmation required'}
(OUT / 'rrf-reranker-metrics.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
(OUT / 'rrf-reranker-perquery.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in results), encoding='utf-8')
print(json.dumps(aggregate, indent=2), flush=True)
print('DCG comparison:', json.dumps(paired['DCG']), flush=True)
print('Complete: download entire output ZIP and executed notebook.', flush=True)
