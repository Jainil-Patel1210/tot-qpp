"""Real CPU model/inference test of Notebook 21; index text is a fixture.

Run in the isolated Python 3.13 / torch 2.11 / Transformers 5.25 environment.
The private index and CUDA execution cannot be reproduced on this machine.
"""
import ast
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/py_sources/21_rrf_cross_encoder.py'


def main():
    assert version('transformers') == '5.25.0'
    assert torch.__version__.split('+')[0] == '2.11.0'
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    text = SOURCE.read_text(encoding='utf-8')
    tree = ast.parse(text)
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in {'load_pinned_reranker', 'score_documents'}]
    assert len(helpers) == 2
    helper_env = {'Path': Path, 'hashlib': hashlib, 'math': math, 'torch': torch,
                  'AutoTokenizer': AutoTokenizer,
                  'AutoModelForSequenceClassification': AutoModelForSequenceClassification}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), 'notebook21_helpers', 'exec'), helper_env)
    model_id = 'cross-encoder/ms-marco-MiniLM-L6-v2'
    revision = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
    print('Loading actual pinned model for CPU integration test...', flush=True)
    tokenizer, model, provenance = helper_env['load_pinned_reranker'](
        model_id, revision, 'cpu', ROOT / '.cache/notebook21-hf')
    assert next(model.parameters()).dtype == torch.float32
    assert provenance['resolved_revision'] == revision
    assert 'model.safetensors' in provenance['files_sha256']
    print('Actual model loaded; provenance verified.', flush=True)
    score = helper_env['score_documents']
    short_docs = ['Venice is a city in Italy, known for canals.',
                  'The novel follows a detective investigating a disappearance.']
    first, _ = score('A film set in Venice with a mysterious disappearance', short_docs,
                     tokenizer, model, 'cpu', 512)
    assert len(first) == 2 and all(math.isfinite(x) for x in first)
    paths = ROOT / 'runs/heldout'
    baseline = {r['qid']: r['docids'] for r in
                [json.loads(x) for x in (paths / 'heldout-batch-01-rrf-rankings.jsonl').read_text(encoding='utf-8').splitlines()]}
    texts = {(r['qid'], r['variant']): r['text'] for r in
             [json.loads(x) for x in (ROOT / 'data/variants/variants-targeted-batch-01-eval.jsonl').read_text(encoding='utf-8').splitlines()]}
    qids = sorted(baseline, key=int)
    assert len(qids) == 500
    query_lengths = [len(tokenizer.encode(texts[q, 'llm_description'], add_special_tokens=False))
                     for q in qids]
    assert max(query_lengths) < 200, max(query_lengths)
    pending_qid = qids[0]
    probe_ids = baseline[pending_qid][:100]
    # Varied lengths exercise both ordinary padding and document-only truncation.
    fixture_texts = {d: f'Page {i}\n' + short_docs[i % 2] +
                     (' A recalled event involving a film character.' * (100 if i % 3 == 0 else 2))
                     for i, d in enumerate(probe_ids)}
    class FixtureReader:
        calls = 0
        def doc(self, docid):
            self.calls += 1
            return SimpleNamespace(raw=lambda: json.dumps({'id': docid, 'contents': fixture_texts[docid]}))
    fixture = FixtureReader()
    parts = text.split('# %%\n')
    with tempfile.TemporaryDirectory(dir=ROOT / '.cache') as temporary:
        temp = Path(temporary).resolve()
        assert temp.is_relative_to((ROOT / '.cache').resolve())
        inp = temp / 'input'; out = temp / 'output'
        inp.mkdir(); out.mkdir()
        config = {'model': model_id, 'revision': revision, 'batch_size': 32, 'max_pair_tokens': 512}
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        checkpoint = out / 'rrf-reranker-checkpoint.jsonl'
        prior = [{'qid': q, 'config_sha256': config_hash,
                  'reranked_docids': baseline[q][:100], 'scores_in_rrf_order': list(range(100, 0, -1)),
                  'truncated_pairs': 0, 'document_texts_sha256': 'fixture-preexisting'} for q in qids[1:]]
        checkpoint.write_text(''.join(json.dumps(r)+'\n' for r in prior), encoding='utf-8')
        env = {'OUT': out, 'INPUT': inp, 'config': config, 'config_hash': config_hash,
               'baseline': baseline, 'qids': qids, 'texts': texts, 'tokenizer': tokenizer,
               'model': model, 'model_snapshot': provenance, 'index_reader': fixture,
               'DEVICE': 'cpu', 'score_documents': score, 'torch': torch, 'Path': Path,
               'json': json, 'math': math, 'os': os, 'time': time, 'hashlib': hashlib}
        real_calls = []
        hook = model.register_forward_hook(lambda m, args, output: real_calls.append(int(output.logits.shape[0])))
        exec(compile(parts[3], 'notebook21_inference_cell', 'exec'), env)
        assert env['recovered'] == 499 and fixture.calls == 100
        assert real_calls == [32, 32, 32, 4], real_calls
        row = env['completed'][pending_qid]
        assert row['truncated_pairs'] == 34
        assert len(row['reranked_docids']) == len(set(row['reranked_docids'])) == 100
        assert set(row['reranked_docids']) == set(probe_ids)
        assert all(math.isfinite(v) for v in row['scores_in_rrf_order'])
        # Restart with a truncated final line: no page reads/model calls repeat.
        with checkpoint.open('a', encoding='utf-8') as f:
            f.write('{"truncated"')
        exec(compile(parts[3], 'notebook21_recovery_cell', 'exec'), env)
        assert env['recovered'] == 500 and fixture.calls == 100 and real_calls == [32, 32, 32, 4]
        hook.remove()
        # Evaluate the real model permutation, preserving all candidate sets.
        outcomes = [json.loads(x) for x in (ROOT / 'results/heldout/heldout-targeted-batch-01-pervariant.jsonl').read_text(encoding='utf-8').splitlines()]
        rank_source = {(r['qid'], r['variant']): r['docids'] for r in
                       [json.loads(x) for x in (paths / 'heldout-targeted-batch-01-rankings.jsonl').read_text(encoding='utf-8').splitlines()]}
        targets = {r['qid']: rank_source[r['qid'], r['variant']][r['rank']-1] for r in outcomes if r['rank']}
        (inp / 'qrels-train-en.txt').write_text(''.join(
            q + ' 0 ' + targets.get(q, 'fixture-missing-'+q) + ' 1\n' for q in qids), encoding='utf-8')
        env.update({'INDEX': inp, 'np': np, 'defaultdict': __import__('collections').defaultdict,
                    'platform': platform, 'lucene_version': 'private index not tested locally',
                    'version': lambda name: version(name) if name != 'pyserini' else 'index interface fixture'})
        exec(compile(parts[4], 'notebook21_evaluation_cell', 'exec'), env)
        expected = json.loads((ROOT / 'results/heldout/heldout-batch-01-rrf-metrics.json').read_text(encoding='utf-8'))['metrics']['fixed_rrf']
        assert all(math.isclose(env['aggregate']['rrf'][m], value, abs_tol=1e-12) for m, value in expected.items())
        assert env['aggregate']['rrf']['S@100'] == env['aggregate']['reranked']['S@100']
        assert env['aggregate']['rrf']['S@1000'] == env['aggregate']['reranked']['S@1000']
    report = {'passed': True, 'python': platform.python_version(),
              'packages': {p: version(p) for p in ['torch', 'transformers', 'huggingface-hub', 'tokenizers', 'safetensors']},
              'device': 'cpu', 'actual_model_loaded': True, 'model_snapshot': provenance,
              'real_inference_batches': [2, 32, 32, 32, 4], 'long_pairs_truncated': 34,
              'all_500_query_token_limits_passed': True, 'max_query_tokens': max(query_lengths),
              'checkpoint_existing_rows': 499, 'real_query_scored': pending_qid,
              'completed_query_rows': 500, 'recovery_without_new_inference': True,
              'baseline_metrics_reproduced': True, 'candidate_set_invariants_passed': True,
              'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'limits': 'Windows CPU test; fixture document text and index-reader interface. Kaggle V3 log already verified private-index access and GPU model load; complete Linux/CUDA run still pending.'}
    destination = ROOT / 'results/failures/notebook21-real-runtime-check.json'
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS: actual model, inference, token limits, checkpoint/recovery, and evaluation.', flush=True)


if __name__ == '__main__':
    main()
