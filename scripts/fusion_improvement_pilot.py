"""Exploratory saved-list/saved-logit experiments; never edits the report.

Write the complete method grid before evaluation. Batch 01 is development
evidence for this new search, not an independent confirmation of its winner.
"""
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/fusion-pilot'
ORDER = ['keywords','llm_keywords_normalized','llm_description']
QIDS = [f'{i:04d}' for i in range(501,1001)]
METRICS = ['DCG','RR','S@1','S@10','S@100','S@1000']


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]


def save(name, data):
    (OUT/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')


def rrf(lists,k):
    scores=defaultdict(float)
    for ids in lists:
        for rank,d in enumerate(ids,1): scores[d]+=1/(k+rank)
    return sorted(scores,key=lambda d:(-scores[d],d)),scores


def round_robin_tail(prefix,lists,depth=1000):
    ids=list(prefix);seen=set(ids);cursors=[0]*len(lists)
    while len(ids)<depth:
        previous=len(ids)
        for j,source in enumerate(lists):
            while cursors[j]<len(source) and source[cursors[j]] in seen:cursors[j]+=1
            if cursors[j]<len(source):
                d=source[cursors[j]];cursors[j]+=1;seen.add(d);ids.append(d)
                if len(ids)==depth:break
        assert len(ids)>previous,'Candidate lists exhausted'
    return ids


def minmax(values):
    low,high=min(values),max(values)
    return [(v-low)/(high-low) if high>low else 0.0 for v in values]


def rank_metrics(rank):
    return {'rank':rank,'DCG':1/math.log2(rank+1) if rank else 0,'RR':1/rank if rank else 0,
            **{f'S@{k}':float(bool(rank and rank<=k)) for k in [1,10,100,1000]}}


def main():
    OUT.mkdir(exist_ok=True)
    paths={'lists':ROOT/'runs/heldout/heldout-targeted-batch-01-rankings.jsonl',
           'scores':ROOT/'runs/reranker/rrf-reranker-checkpoint.jsonl',
           'labels':ROOT/'results/heldout/heldout-targeted-batch-01-pervariant.jsonl'}
    methods=['rrf_k60','cross_encoder_replace','rrf_k20','rrf_k100','rrf_ce_rank_fusion_k60',
             'rrf_ce_minmax_alpha025','rrf_ce_minmax_alpha050','rrf_ce_minmax_alpha075',
             'rrf_k20_top200_roundrobin_tail','rrf_k60_top200_roundrobin_tail','rrf_k100_top200_roundrobin_tail']
    plan={'date':'2026-12-03','split':'already examined train qids 0501-1000; exploratory',
          'methods':methods,'variant_order':ORDER,'depth':1000,'reranker_depth':100,
          'rrf_constants':[20,60,100],'protected_tail_prefix':200,
          'roundrobin':'Keep RRF top200; repeatedly add one unseen page from each original list in fixed variant order. Coverage is not guaranteed.',
          'rank_fusion':'Equal-weight RRF k60 between original and CE permutations of the SAME top100; append original ranks101-1000 unchanged.',
          'score_fusion':'Per-query minmax normalize actual original RRF scores and saved CE logits on the same top100; alpha weights CE; ties retain original RRF order; tail unchanged.',
          'selection_policy':'Report every method. Any development winner is a candidate for a separate frozen confirmation; no automatic adoption or report edits.',
          'bootstrap':{'resamples':10000,'seed':42,'unit':'query','intervals':'unadjusted exploratory'},
          'sources_sha256':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()},
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save('plan.json',plan)
    ingested=json.loads((ROOT/'results/heldout/rrf-reranker-ingestion-validation.json').read_text())
    assert plan['sources_sha256']['scores']==ingested['files_sha256']['rrf-reranker-checkpoint.jsonl']
    assert plan['sources_sha256']['lists']==json.loads((ROOT/'results/heldout/heldout-batch-01-ingestion-validation.json').read_text())['rankings_sha256']
    source={(r['qid'],r['variant']):r['docids'] for r in rows(paths['lists'])}
    labels={(r['qid'],r['variant']):r for r in rows(paths['labels'])}
    checkpoints={r['qid']:r for r in rows(paths['scores'])}
    assert len(source)==len(labels)==1500 and set(checkpoints)==set(QIDS)
    targets={}
    for q in QIDS:
        for k in ORDER:
            if labels[q,k]['rank']:
                d=source[q,k][labels[q,k]['rank']-1]
                assert q not in targets or targets[q]==d
                targets[q]=d
    assert len(targets)==383
    records={m:[] for m in methods};tail_changes={m:[] for m in methods if 'tail' in m}
    started=time.perf_counter()
    for q in QIDS:
        lists=[source[q,k] for k in ORDER]
        full={k:rrf(lists,k) for k in [20,60,100]}
        base=full[60][0][:1000];top=base[:100]
        logits=checkpoints[q]['scores_in_rrf_order']
        ce_order=sorted(range(100),key=lambda j:(-logits[j],j))
        ce=[top[j] for j in ce_order]
        assert ce==checkpoints[q]['reranked_docids']
        results={'rrf_k60':base,'cross_encoder_replace':ce+base[100:],
                 'rrf_k20':full[20][0][:1000],'rrf_k100':full[100][0][:1000]}
        # Different from cross-encoder search: this only reorders already retrieved pages.
        ce_ranks={d:i for i,d in enumerate(ce,1)}
        vote=[1/(60+j+1)+1/(60+ce_ranks[d]) for j,d in enumerate(top)]
        permutation=sorted(range(100),key=lambda j:(-vote[j],j))
        results['rrf_ce_rank_fusion_k60']=[top[j] for j in permutation]+base[100:]
        a=minmax([full[60][1][d] for d in top]);b=minmax(logits)
        for alpha,name in [(.25,'025'),(.5,'050'),(.75,'075')]:
            values=[(1-alpha)*x+alpha*y for x,y in zip(a,b)]
            permutation=sorted(range(100),key=lambda j:(-values[j],j))
            results['rrf_ce_minmax_alpha'+name]=[top[j] for j in permutation]+base[100:]
        for k in [20,60,100]:
            name=f'rrf_k{k}_top200_roundrobin_tail'
            results[name]=round_robin_tail(full[k][0][:200],lists)
            assert results[name][:200]==full[k][0][:200]
        assert set(results)==set(methods)
        for name,ids in results.items():
            assert len(ids)==len(set(ids))==1000 and set(ids)<=set(full[60][0])
            if name.startswith('rrf_ce_'):
                assert set(ids[:100])==set(top) and ids[100:]==base[100:]
            target=targets.get(q);rank=ids.index(target)+1 if target in ids else None
            record={'qid':q,**rank_metrics(rank)};records[name].append(record)
            if name in tail_changes:
                old=target in base;new=target in ids
                if old!=new:tail_changes[name].append({'qid':q,'gained':new,'lost':old})
    aggregate={name:{m:sum(r[m] for r in data)/500 for m in METRICS} for name,data in records.items()}
    original=json.loads((ROOT/'results/heldout/rrf-reranker-metrics.json').read_text())
    for ours,theirs in [('rrf_k60','rrf'),('cross_encoder_replace','reranked')]:
        for m in METRICS:assert math.isclose(aggregate[ours][m],original['metrics'][theirs][m],abs_tol=1e-12)
    idx=np.random.default_rng(42).integers(0,500,size=(10000,500))
    comparisons={}
    for name in methods:
        comparisons[name]={}
        for baseline in ['rrf_k60','cross_encoder_replace']:
            comparison={}
            for m in METRICS:
                delta=np.array([a[m]-b[m] for a,b in zip(records[name],records[baseline])])
                comparison[m]={'mean_difference':float(delta.mean()),
                               'paired_bootstrap_95pct_CI':np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist(),
                               'wins':int((delta>0).sum()),'losses':int((delta<0).sum()),'ties':int((delta==0).sum())}
            comparisons[name][baseline]=comparison
    tail_summary={name:{'targets_gained':sum(r['gained'] for r in values),
                        'targets_lost':sum(r['lost'] for r in values),'queries':values}
                  for name,values in tail_changes.items()}
    result={'plan':plan,'qids':500,'metrics':aggregate,'paired_comparisons':comparisons,
            'tail_coverage_changes_vs_rrf60':tail_summary,
            'union_targets':383,'common_misses':117,'elapsed_seconds':round(time.perf_counter()-started,2),
            'all_methods_validated':True,'baseline_and_ce_metrics_reproduced':True,
            'interpretation':'Exploratory method/parameter search on observed batch01. Intervals are unadjusted and do not validate a winner selected from this table; fresh confirmation required.'}
    save('metrics.json',result)
    with (OUT/'perquery.jsonl').open('w',encoding='utf-8',newline='\n') as f:
        for name in methods:
            for r in records[name]:f.write(json.dumps({'method':name,**r})+'\n')
    print('Method | DCG | RR | S@1 | S@10 | S@1000 | paired DCG CI vs RRF60')
    for name in methods:
        v=aggregate[name];ci=comparisons[name]['rrf_k60']['DCG']['paired_bootstrap_95pct_CI']
        print(f"{name} | {v['DCG']:.6f} | {v['RR']:.6f} | {v['S@1']:.3f} | {v['S@10']:.3f} | {v['S@1000']:.3f} | [{ci[0]:.6f}, {ci[1]:.6f}]")
    print('Tail gains/losses:',{n:(v['targets_gained'],v['targets_lost']) for n,v in tail_summary.items()})
    print('Elapsed seconds:',result['elapsed_seconds'])


if __name__=='__main__':main()
