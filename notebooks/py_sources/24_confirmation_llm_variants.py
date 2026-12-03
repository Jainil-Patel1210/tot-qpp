# %% [markdown]
# # 24 — Fixed rewrites for fresh confirmation qids 1001–1500
# Attach only the private BM25 index Dataset, enable Internet and use a T4 GPU.
# Save & Run All. Same Qwen3B revision, prompts and greedy decoding as Notebook16.
# This does NOT read relevance labels. It prepares a new 500-query comparison
# of fixed RRF against the fusion recipe selected on the earlier batch.
# Download the whole output ZIP and the executed notebook when complete.

# %%
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch
assert torch.cuda.is_available(), 'Select a GPU for this run'
INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
matches=list(INPUT.rglob('queries-train-en.jsonl'))
assert len(matches)==1,matches
SOURCE=matches[0]
SOURCE_SHA256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert SOURCE_SHA256=='6b781fff87c6ae87022bc2466419e1f720f4c9e2281c1de835f5240e7eb7871d'
queries=[json.loads(line) for line in SOURCE.open(encoding='utf-8') if line.strip()]
queries.sort(key=lambda x:int(x['query_id']))
assert len(queries)==4000 and [str(q['query_id']) for q in queries]==[f'{i:04d}' for i in range(1,4001)]
batch=queries[1000:1500]
qids=[str(q['query_id']) for q in batch]
assert qids==[f'{i:04d}' for i in range(1001,1501)]
MODEL_ID='Qwen/Qwen2.5-3B-Instruct'
MODEL_REVISION='aa8e72537993ba99e69dfaafa59ed015b17504d1'
SYSTEM = ('You rewrite vague tip-of-the-tongue descriptions into search queries. '
          'Preserve concrete positive clues. Omit names mentioned only as exclusions, '
          'because lexical search may otherwise promote the excluded item. Do not answer '
          'the question or add facts not supported by the description. Output only the rewrite.')
PROMPTS = {
    'llm_keywords': 'Rewrite the description as a concise keyword search query of at most 35 words. Keep distinctive entities, events, dates, and relationships. Description:\n',
    'llm_description': 'Rewrite the description as one concise factual search sentence of at most 50 words. Remove memories, hedges, and requests for help, but preserve the concrete clues. Description:\n',
}
FROZEN_FUSION={
    'experiment':'fresh-batch02-hybrid-confirmation-v1',
    'development_qids':'0501-1000; recipes selected using that examined batch',
    'confirmation_qids':'1001-1500',
    'primary_comparison':'minmax_blend_alpha075 minus fixed_rrf_k60; mean DCG',
    'secondary_comparisons':['equal_rank_fusion_k60 minus fixed_rrf_k60','cross_encoder_replace minus fixed_rrf_k60'],
    'candidate_variants':['keywords','llm_keywords_normalized','llm_description'],
    'retrieval':{'k1':0.9,'b':0.4,'depth':1000},
    'rrf':{'k':60,'weights':[1,1,1],'tie_rule':'score descending then lexicographic docid'},
    'cross_encoder':{'model':'cross-encoder/ms-marco-MiniLM-L6-v2','revision':'233902d25c440f23af6f7d6e94d2946bac0bee0a',
                     'depth':100,'precision':'float32','pair_tokens':512,'truncation':'only_second'},
    'primary_fusion':{'normalization':'per-query minmax of RRF scores and CE logits on the same top100; constant vector becomes zero',
                      'ce_weight':0.75,'rrf_weight':0.25,'tie_rule':'original RRF position',
                      'tail':'positions101-1000 unchanged'},
    'rank_fusion':{'k':60,'weights':[1,1],'pool':'same top100','tie_rule':'original RRF position','tail':'positions101-1000 unchanged'},
    'evaluation':{'primary':'DCG','also_report':['RR','S@1','S@10','S@100','S@1000'],
                  'bootstrap_resamples':10000,'bootstrap_seed':42,'unit':'query'},
    'no_tuning':'No alpha, k, prompt, model, depth or tail changes after confirmation outcomes are seen.'
}
config={'batch_id':2,'batch_size':500,'first_qid':'1001','last_qid':'1500',
        'qid_sha256':hashlib.sha256('\n'.join(qids).encode()).hexdigest(),
        'source_sha256':SOURCE_SHA256,'model':MODEL_ID,'model_revision':MODEL_REVISION,
        'system_prompt':SYSTEM,'prompts':PROMPTS,'decoding':{'do_sample':False,'max_new_tokens':96},
        'precision':'float16','fusion_confirmation':FROZEN_FUSION}
config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
(OUT/'confirmation-batch02-config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
print('GPU:',torch.cuda.get_device_name(0),'queries:',len(qids),'qid range:',qids[0],qids[-1],flush=True)
print('No relevance labels read; fixed confirmation recipe saved. Need 1,000 rewrites.',flush=True)

# %%
import subprocess
print('Installing pinned generation stack...',flush=True)
subprocess.run(['python','-m','pip','install','-q','transformers==4.57.6','huggingface-hub==0.36.0',
                'tokenizers==0.22.1','safetensors==0.8.0','accelerate==1.12.0'],check=True)
assert version('transformers')=='4.57.6' and version('huggingface-hub')=='0.36.0'
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM
snapshot=Path(snapshot_download(repo_id=MODEL_ID,revision=MODEL_REVISION,cache_dir='/tmp/confirmation24-hf',
    allow_patterns=['config.json','generation_config.json','model*.safetensors','model*.json',
                    'tokenizer*.json','special_tokens_map.json','vocab.json','merges.txt']))
assert snapshot.name==MODEL_REVISION and (snapshot/'config.json').is_file()
tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,
                                         torch_dtype=torch.float16,device_map={'':0}).eval()
assert model.device.type=='cuda' and model.dtype==torch.float16
model_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir() if p.is_file()}
print('Pinned Qwen3B FP16 loaded on GPU0; public snapshot revision verified:',snapshot.name,flush=True)

# %%
def rewrite(query,instruction):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':instruction+query}]
    ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt').to(model.device)
    assert ids.ndim==2 and ids.shape[0]==1 and ids.shape[-1]<2048,ids.shape
    with torch.inference_mode():
        generated=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=96,
                                 do_sample=False,pad_token_id=tokenizer.eos_token_id)
    output=generated[0,ids.shape[-1]:]
    text=' '.join(tokenizer.decode(output,skip_special_tokens=True).split())
    assert text,'Empty rewrite'
    eos=model.generation_config.eos_token_id
    eos_ids={eos} if isinstance(eos,int) else set(eos or [])
    return text,int(len(output)),bool(len(output)==96 and int(output[-1]) not in eos_ids)


def recover(paths):
    assert len(paths)<=1,paths
    recovered={}
    if paths:
        lines=paths[0].read_text(encoding='utf-8').splitlines()
        for i,line in enumerate(lines):
            if not line.strip():continue
            try:row=json.loads(line)
            except json.JSONDecodeError:
                assert i==len(lines)-1,'Corrupt checkpoint before final line'
                print('Discarding incomplete final checkpoint line',flush=True)
                break
            key=(row['qid'],row['variant'])
            assert key[0] in qids and key[1] in PROMPTS and key not in recovered
            assert row['config_sha256']==config_hash and isinstance(row['text'],str) and row['text'].strip()
            recovered[key]=row
    return recovered


destination=OUT/'variants-llm-train-batch-02-en.jsonl'
prior=[destination] if destination.is_file() else list(INPUT.rglob(destination.name))
completed=recover(prior)
recovered_count=len(completed)
started=time.time()
print('Recovered rewrites:',recovered_count,'/ 1000',flush=True)
with destination.open('w',encoding='utf-8') as f:
    for item in batch:
        qid=str(item['query_id'])
        for kind,instruction in PROMPTS.items():
            key=(qid,kind)
            if key in completed:row=completed[key]
            else:
                text,n,capped=rewrite(item['query'],instruction)
                row={'qid':qid,'variant':kind,'text':text,'config_sha256':config_hash,
                     'generated_tokens':n,'hit_token_cap':capped}
                completed[key]=row
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        count=len(completed)
        if qid==qids[0] or (int(qid)-1000)%25==0:
            print('GPU generation ready; rewrites',count,'/ 1000; elapsed',round((time.time()-started)/60,1),'min; checkpoint saved',flush=True)
assert set(completed)=={(q,k) for q in qids for k in PROMPTS}
manifest={'config_sha256':config_hash,'model':MODEL_ID,'model_revision':MODEL_REVISION,
          'batch_id':2,'batch_size':500,'first_qid':qids[0],'last_qid':qids[-1],
          'qid_sha256':config['qid_sha256'],'source_sha256':SOURCE_SHA256,'queries':500,'rows':1000,
          'variant_types':list(PROMPTS),'recovered_rows':recovered_count,
          'elapsed_minutes_this_run':round((time.time()-started)/60,2),
          'token_capped_outputs':sum(r['hit_token_cap'] for r in completed.values()),
          'variants_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
          'model_files_sha256':model_files_sha256,
          'packages':{p:version(p) for p in ['torch','transformers','huggingface-hub','tokenizers','safetensors','accelerate']}}
(OUT/'llm-variants-train-batch-02-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Complete. Download full output ZIP and executed notebook. CPU retrieval follows; no quality result yet.',flush=True)
