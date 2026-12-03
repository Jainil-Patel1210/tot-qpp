"""Validate and retain Notebook 21's real reranking outputs independently.

Reconstruct RRF from the original three lists, recover observed target IDs
from previously validated single-target outcomes, and recompute every metric
and paired interval. Large checkpoints/rankings/native logs stay outside Git.
"""
import hashlib
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / 'results/heldout'
QIDS = [f'{i:04d}' for i in range(501, 1001)]
KINDS = ['keywords', 'llm_keywords_normalized', 'llm_description']
METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(data):
    return [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]


def by_qid(data):
    values = rows(data)
    result = {r['qid']: r for r in values}
    assert len(values) == len(result) == 500 and set(result) == set(QIDS)
    return result


def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (a, b)


def metric(rank):
    return {'rank': rank, 'DCG': 1/math.log2(rank+1) if rank else 0,
            'RR': 1/rank if rank else 0,
            **{f'S@{k}': float(bool(rank and rank <= k)) for k in [1, 10, 100, 1000]}}


def main(archive, notebook):
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        payload = {name: z.read(name) for name in z.namelist()}
    names = ['rrf-reranker-'+s for s in ['config.json', 'preflight.json', 'metrics.json',
                                        'checkpoint.jsonl', 'rankings.jsonl', 'perquery.jsonl']]
    assert set(names) <= set(payload)
    config, preflight, summary = [json.loads(payload[n]) for n in names[:3]]
    checkpoints, rankings, outcomes = [by_qid(payload[n]) for n in names[3:]]
    prepared = load(ROOT/'notebooks/21_rrf_cross_encoder.ipynb')
    executed = load(notebook)
    code = lambda n: [''.join(c['source']).strip() for c in n['cells'] if c['cell_type']=='code']
    assert code(prepared) == code(executed), 'Executed code differs from prepared code'
    cells = [c for c in executed['cells'] if c['cell_type']=='code']
    assert [c['execution_count'] for c in cells] == [1, 2, 3, 4]
    assert not [o for c in cells for o in c.get('outputs', []) if o.get('output_type')=='error']
    output = '\n'.join(''.join(o.get('text', [])) for c in cells for o in c.get('outputs', []))
    assert 'Reranked 500 / 500' in output and 'Complete: download entire output ZIP' in output
    original = ROOT/'runs/heldout/heldout-targeted-batch-01-rankings.jsonl'
    textpath = ROOT/'data/variants/variants-targeted-batch-01-eval.jsonl'
    manifest = load(HELD/'heldout-targeted-batch-01-manifest.json')
    prior_validation = load(HELD/'heldout-batch-01-ingestion-validation.json')
    assert sha(original.read_bytes()) == config['rankings_sha256'] == prior_validation['rankings_sha256']
    assert sha(textpath.read_bytes()) == config['texts_sha256']
    assert config['qid_sha256'] == sha('\n'.join(QIDS).encode()) == manifest['qid_sha256']
    train_hash = load(ROOT/'results/train/model-size-pilot-config.json')['source_sha256']
    assert config['train_source_sha256'] == train_hash
    assert config['index_documents'] == 6407814
    assert config['model'] == 'cross-encoder/ms-marco-MiniLM-L6-v2'
    assert config['revision'] == '233902d25c440f23af6f7d6e94d2946bac0bee0a'
    assert config['rrf'] == {'k':60,'weights':[1,1,1],'tie_rule':'score descending then docid'}
    assert (config['rerank_depth'], config['output_depth'], config['max_pair_tokens'],
            config['batch_size'], config['precision'], config['truncation']) == (100,1000,512,32,'float32','only_second (document)')
    config_hash = sha(json.dumps(config, sort_keys=True).encode())
    assert config_hash == summary['config_sha256']
    assert summary['qids'] == 500 and summary['pairs'] == 50000
    assert summary['recovered_queries'] == 0
    assert summary['bootstrap'] == {'resamples':10000,'seed':42,'unit':'query'}
    assert summary['device'] == 'cuda:0' and summary['gpu'] == 'Tesla T4'
    assert summary['packages']['transformers'] == '5.25.0' and summary['packages']['pyserini']=='2.5.0'
    assert summary['lucene_version'] == preflight['lucene_version'] == '10.5.0'
    assert preflight['passed'] and preflight['pairs_scored']==2
    assert len(preflight['scores'])==2 and all(math.isfinite(s) for s in preflight['scores'])
    local_model = load(ROOT/'results/failures/notebook21-real-runtime-check.json')['model_snapshot']
    assert preflight['model_snapshot'] == summary['model_snapshot'] == local_model
    source_rows = rows(original.read_bytes())
    source = {(r['qid'],r['variant']):r['docids'] for r in source_rows}
    assert len(source_rows) == len(source) == 1500
    old_outcomes = {(r['qid'],r['variant']):r for r in rows((HELD/'heldout-targeted-batch-01-pervariant.jsonl').read_bytes())}
    old_rrf = by_qid((ROOT/'runs/heldout/heldout-batch-01-rrf-rankings.jsonl').read_bytes())
    old_metrics = by_qid((HELD/'heldout-batch-01-rrf-perquery.jsonl').read_bytes())
    targets = {}
    for q in QIDS:
        for k in KINDS:
            rank = old_outcomes[q,k]['rank']
            if rank:
                target = source[q,k][rank-1]
                assert q not in targets or targets[q] == target
                targets[q] = target
    assert len(targets)==383
    verified = []
    transitions=[]
    for q in QIDS:
        score = defaultdict(float)
        for k in KINDS:
            for rank,d in enumerate(source[q,k],1): score[d]+=1/(60+rank)
        before = sorted(score,key=lambda d:(-score[d],d))[:1000]
        assert before==old_rrf[q]['docids']
        row=checkpoints[q]
        assert row['config_sha256']==config_hash
        assert re.fullmatch('[a-f0-9]{64}',row['document_texts_sha256'])
        assert isinstance(row['truncated_pairs'],int) and 0<=row['truncated_pairs']<=100
        logits=row['scores_in_rrf_order']
        assert len(logits)==100 and all(isinstance(s,(float,int)) and math.isfinite(s) for s in logits)
        permutation=sorted(range(100),key=lambda j:(-logits[j],j))
        assert row['reranked_docids']==[before[j] for j in permutation]
        assert len(set(row['reranked_docids']))==100 and set(row['reranked_docids'])==set(before[:100])
        after=rankings[q]['docids']
        assert after==row['reranked_docids']+before[100:]
        assert len(after)==len(set(after))==1000 and set(after)==set(before)
        target=targets.get(q)
        ranks=[ids.index(target)+1 if target in ids else None for ids in [before,after]]
        expected={'qid':q,'rrf':metric(ranks[0]),'reranked':metric(ranks[1])}
        assert outcomes[q]==expected,(q,outcomes[q],expected)
        assert old_metrics[q]=={'qid':q,**expected['rrf']}
        assert expected['rrf']['S@100']==expected['reranked']['S@100']
        assert expected['rrf']['S@1000']==expected['reranked']['S@1000']
        verified.append(expected)
        if ranks[0]!=ranks[1]:
            transitions.append({'qid':q,'rrf_rank':ranks[0],'reranked_rank':ranks[1],
                                'DCG_difference':expected['reranked']['DCG']-expected['rrf']['DCG']})
    for system in ['rrf','reranked']:
        for m in METRICS: close(sum(r[system][m] for r in verified)/500,summary['metrics'][system][m])
    indices=np.random.default_rng(42).integers(0,500,size=(10000,500))
    for m in METRICS:
        delta=np.array([r['reranked'][m]-r['rrf'][m] for r in verified])
        supplied=summary['paired_vs_rrf'][m]
        close(delta.mean(),supplied['mean_difference'])
        ci=np.quantile(delta[indices].mean(axis=1),[.025,.975])
        for x,y in zip(ci,supplied['paired_bootstrap_95pct_CI']): close(x,y)
        assert [int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())]==[supplied[k] for k in ['wins','losses','ties']]
    assert sum(row['truncated_pairs'] for row in checkpoints.values())==summary['truncated_pairs']
    # Extra diagnostic: all changed target ranks are within the reranked window.
    assert len(transitions)==218 and all(1<=r['rrf_rank']<=100 and 1<=r['reranked_rank']<=100 for r in transitions)
    top_gain=sorted(transitions,key=lambda r:-r['DCG_difference'])[:5]
    top_loss=sorted(transitions,key=lambda r:r['DCG_difference'])[:5]
    native_log=payload.get('hs_err_pid22.log',b'').decode(errors='replace')
    report={'passed':True,'archive_sha256':sha(archive.read_bytes()),
            'executed_notebook_sha256':sha(notebook.read_bytes()),
            'files_sha256':{n:sha(b) for n,b in payload.items()},
            'executed_code_matches_prepared':True,'executed_cells':4,'notebook_error_outputs':0,
            'qids':500,'pair_scores_checked':50000,'ranked_ids_checked':500000,
            'all_metrics_and_six_paired_intervals_recomputed':True,
            'rrf_reconstruction_matches_all_500_saved_lists':True,
            'top100_permutations_and_tail900_validated':True,
            'model_snapshot_matches_real_local_test':True,
            'truncated_pairs':summary['truncated_pairs'],'truncated_fraction':summary['truncated_pairs']/50000,
            'known_target_ids_from_prior_lists':len(targets),'candidate_union_common_misses':500-len(targets),
            'changed_target_ranks':len(transitions),'largest_DCG_gains':top_gain,'largest_DCG_losses':top_loss,
            'native_jvm_crash_log_present':bool(native_log),
            'native_log_summary': 'SIGSEGV in libc; log elapsed time about 3844 s. All four notebook cells completed and all final records validate. Exact crash cause/timing relative to kernel teardown is not established.' if native_log else None,
            'limits':'No private index or full train qrels locally. Stored-page text hashes have valid form but cannot be independently recomputed; target IDs are derived from previously validated single-target ranks. All-common misses cannot be recovered by reordering this unchanged pool.',
            'interpretation':'Small positive point DCG; paired interval includes zero; no established gain over RRF. This is exploratory on already examined batch 01.'}
    run_dir=ROOT/'runs/reranker';run_dir.mkdir(exist_ok=True)
    for name,data in payload.items():
        # Never extract untrusted archive paths; only use the known output names.
        if name in names or name=='hs_err_pid22.log':
            destination=HELD/name if name in names[:3]+[names[-1]] else run_dir/name
            destination.write_bytes(data)
    (HELD/'rrf-reranker-ingestion-validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
    (ROOT/'notebooks/executed').mkdir(exist_ok=True)
    shutil.copy2(notebook,ROOT/'notebooks/executed/21_rrf_cross_encoder.executed.ipynb')
    print(json.dumps({'validation':report,'metrics':summary['metrics'],'paired_DCG':summary['paired_vs_rrf']['DCG']},indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
