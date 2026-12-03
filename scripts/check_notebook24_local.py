"""Real pinned tokenizer + tiny Qwen tensor/API check; no 3B weight download.

Use the isolated Transformers4 test packages with the existing CPU torch
environment. This is not a GPU test or a retrieval-quality experiment.
"""
import ast
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'notebooks/py_sources/24_confirmation_llm_variants.py'


def main():
    assert version('transformers')=='4.57.6' and version('tokenizers')=='0.22.1'
    torch.set_num_threads(4)
    tree=ast.parse(SOURCE.read_text())
    constants={}
    for n in tree.body:
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Name):
                    try:constants[t.id]=ast.literal_eval(n.value)
                    except (ValueError,TypeError):pass
    snapshot=Path(snapshot_download(constants['MODEL_ID'],revision=constants['MODEL_REVISION'],
        cache_dir=str(ROOT/'.cache/confirmation24-tokenizer'),
        allow_patterns=['config.json','generation_config.json','tokenizer*.json','special_tokens_map.json','vocab.json','merges.txt']))
    assert snapshot.name==constants['MODEL_REVISION']
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    lengths=[]
    texts=[]
    with (ROOT/'data/variants/variants-train-en.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['variant']=='original' and 1001<=int(row['qid'])<=1500:texts.append(row['text'])
    assert len(texts)==500
    for text in texts:
        for prompt in constants['PROMPTS'].values():
            messages=[{'role':'system','content':constants['SYSTEM']},{'role':'user','content':prompt+text}]
            ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt')
            assert ids.ndim==2 and ids.shape[0]==1 and ids.shape[1]<2048
            lengths.append(ids.shape[1])
    # Test the real Qwen generation class/helper without loading 6GB of weights.
    cfg=AutoConfig.from_pretrained(str(snapshot),local_files_only=True)
    cfg.hidden_size=16;cfg.intermediate_size=32;cfg.num_hidden_layers=1
    cfg.num_attention_heads=2;cfg.num_key_value_heads=1;cfg.tie_word_embeddings=True
    torch.manual_seed(42)
    model=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.float32).eval()
    env={'torch':torch,'tokenizer':tokenizer,'model':model,'SYSTEM':constants['SYSTEM'],
         'json':json,'qids':[f'{i:04d}' for i in range(1001,1501)],'PROMPTS':constants['PROMPTS'],'config_hash':'fixture'}
    for name in ['rewrite','recover']:
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),env)
    text,n,capped=env['rewrite']('I remember a film about a clock and a railway station.',constants['PROMPTS']['llm_description'])
    assert text.strip() and 1<=n<=96 and isinstance(capped,bool)
    old_tree=ast.parse((ROOT/'notebooks/py_sources/16_heldout_llm_variants.py').read_text())
    old_fn=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name=='rewrite')
    old_fn.name='old_rewrite'
    exec(compile(ast.Module(body=[old_fn],type_ignores=[]),'old_rewrite','exec'),env)
    old_text=env['old_rewrite']('I remember a film about a clock and a railway station.',constants['PROMPTS']['llm_description'])
    assert old_text==text,'Explicit single-sequence attention mask changed the helper output'
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache') as temp:
        p=Path(temp)/'partial.jsonl'
        row={'qid':'1001','variant':'llm_keywords','text':'fixture clue','config_sha256':'fixture'}
        p.write_text(json.dumps(row)+'\n{"incomplete',encoding='utf-8')
        recovered=env['recover']([p]);assert recovered=={('1001','llm_keywords'):row}
        assert env['recover']([])=={}
        p.write_text(json.dumps({**row,'config_sha256':'wrong'})+'\n',encoding='utf-8')
        try:env['recover']([p])
        except AssertionError:pass
        else:raise AssertionError('Wrong recipe checkpoint accepted')
    result={'passed':True,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'packages':{p:version(p) for p in ['torch','transformers','huggingface-hub','tokenizers','accelerate']},
            'real_pinned_Qwen_tokenizer':True,'formatted_prompts_checked':1000,'max_input_tokens':max(lengths),
            'tiny_actual_Qwen_generation_helper_passed':True,'explicit_attention_mask_matches_previous_helper':True,
            'checkpoint_recovery_and_wrong_recipe_rejection':True,
            'tokenizer_files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir() if p.is_file()},
            'limits':'CPU tensor/API check using randomly initialized tiny Qwen, not the full 3B weights or CUDA. Prompt-length check uses saved whitespace-normalized original variants; raw Kaggle inputs are also asserted in Notebook24. No labels or retrieval outcomes for confirmation qids were used.'}
    (ROOT/'results/fusion-pilot/notebook24-local-check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
