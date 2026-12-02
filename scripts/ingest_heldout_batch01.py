"""Validate/save the supplied Notebook 17 archive before frozen evaluation."""
import ast
import hashlib
import json
import math
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main(archive, notebook):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        payload = {n: z.read(n) for n in z.namelist()}
    manifest = json.loads(payload['heldout-targeted-batch-01-manifest.json'])
    def rows(name):
        return [json.loads(x) for x in payload[name].decode('utf-8').splitlines() if x.strip()]
    outcomes = rows('heldout-targeted-batch-01-pervariant.jsonl')
    rankings = rows('heldout-targeted-batch-01-rankings.jsonl')
    texts = rows('variants-targeted-batch-01-eval.jsonl')
    nb = load(notebook)
    prepared = load(ROOT / 'notebooks/17_heldout_targeted_retrieval.ipynb')
    def code(n):
        return [''.join(c['source']).strip() for c in n['cells'] if c['cell_type'] == 'code']
    assert code(nb) == code(prepared), 'Executed code differs'
    cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert [c['execution_count'] for c in cells] == list(range(1, 7))
    assert not [o for c in cells for o in c.get('outputs', []) if o.get('output_type') == 'error']
    qids = [f'{i:04d}' for i in range(501, 1001)]
    order = ['keywords', 'llm_keywords_normalized', 'llm_description']
    expected = {(q, k) for q in qids for k in order}
    metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
    assert manifest['qid_sha256'] == hashlib.sha256('\n'.join(qids).encode()).hexdigest()
    assert manifest['candidate_order'] == order
    assert manifest['positive_qrels'] == manifest['batch_size'] == 500
    assert manifest['bm25'] == {'k1': 0.9, 'b': 0.4, 'depth': 1000}
    assert manifest['index_documents'] == 6407814
    variant_dir = ROOT / 'data/variants'
    for kind, name in [('llm', 'variants-llm-train-batch-01-en.jsonl'),
                       ('rule', 'variants-train-en.jsonl')]:
        assert manifest[kind + '_sha256'] == hashlib.sha256((variant_dir / name).read_bytes()).hexdigest()
    by = {(r['qid'], r['variant']): r for r in outcomes}
    ranked = {(r['qid'], r['variant']): r for r in rankings}
    textmap = {(r['qid'], r['variant']): r['text'] for r in texts}
    assert len(outcomes) == len(rankings) == len(texts) == 1500
    assert set(by) == set(ranked) == set(textmap) == expected
    source = (ROOT / 'notebooks/py_sources/17_heldout_targeted_retrieval.py').read_text(encoding='utf-8')
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'normalize_keywords')
    env = {'re': re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'normalize', 'exec'), env)
    def text_rows(name):
        return {(r['qid'], r['variant']): r['text'] for r in
                [json.loads(x) for x in (variant_dir / name).read_text(encoding='utf-8').splitlines()]}
    original = text_rows('variants-llm-train-batch-01-en.jsonl')
    rules = text_rows('variants-train-en.jsonl')
    targets = {}
    for (qid, kind), row in by.items():
        rankrow = ranked[qid, kind]
        for name in ['rule_sha256', 'llm_sha256']:
            assert row[name] == rankrow[name] == manifest[name]
        ids, rank = rankrow['docids'], row['rank']
        assert len(ids) == len(set(ids)) == row['retrieved'] <= 1000
        assert rank is None or 1 <= rank <= len(ids)
        wanted = {'DCG': 1 / math.log2(rank + 1) if rank else 0,
                  'RR': 1 / rank if rank else 0,
                  **{f'S@{n}': float(bool(rank and rank <= n)) for n in [1, 10, 100, 1000]}}
        assert all(math.isclose(row[n], v, abs_tol=1e-12) for n, v in wanted.items())
        assert all(math.isfinite(v) for v in row['score_features'].values())
        if rank:
            target = ids[rank - 1]
            assert qid not in targets or targets[qid] == target
            targets[qid] = target
    for qid in qids:
        assert textmap[qid, 'keywords'] == rules[qid, 'keywords']
        assert textmap[qid, 'llm_description'] == original[qid, 'llm_description']
        assert textmap[qid, 'llm_keywords_normalized'] == env['normalize_keywords'](original[qid, 'llm_keywords'])
        if qid in targets:
            for kind in order:
                ids = ranked[qid, kind]['docids']
                assert (ids.index(targets[qid]) + 1 if targets[qid] in ids else None) == by[qid, kind]['rank']
    for kind in order:
        for name in metrics:
            assert math.isclose(sum(by[q, kind][name] for q in qids) / 500,
                                manifest['metrics'][kind][name], abs_tol=1e-12)
    for name in metrics:
        assert math.isclose(sum(by[q, max(order, key=lambda k: by[q, k]['DCG'])][name] for q in qids) / 500,
                            manifest['metrics']['three_variant_oracle'][name], abs_tol=1e-12)
    held = ROOT / 'results/heldout'
    runs = ROOT / 'runs/heldout'
    held.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    for name in ['heldout-targeted-batch-01-manifest.json', 'heldout-targeted-batch-01-pervariant.jsonl']:
        (held / name).write_bytes(payload[name])
    (runs / 'heldout-targeted-batch-01-rankings.jsonl').write_bytes(payload['heldout-targeted-batch-01-rankings.jsonl'])
    (variant_dir / 'variants-targeted-batch-01-eval.jsonl').write_bytes(payload['variants-targeted-batch-01-eval.jsonl'])
    shutil.copyfile(notebook, ROOT / 'notebooks/17_heldout_targeted_retrieval.ipynb')
    report = {'qids': 500, 'rows': 1500, 'code_matches_prepared': True,
              'notebook_errors': 0, 'source_hashes_match': True, 'normalization_and_texts_match': True,
              'aggregates_recomputed': True, 'consistent_observed_target_ids': len(targets),
              'common_misses': 500 - len(targets),
              'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'rankings_sha256': hashlib.sha256(payload['heldout-targeted-batch-01-rankings.jsonl']).hexdigest(),
              'executed_notebook_sha256': hashlib.sha256(notebook.read_bytes()).hexdigest(),
              'limitation': 'No full qrels locally; observed target IDs cross-checked between lists; single-target count verified from executed notebook.'}
    (held / 'heldout-batch-01-ingestion-validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
