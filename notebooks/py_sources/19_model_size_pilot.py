# %% [markdown]
# # 19 — Controlled Qwen 3B versus 7B rewrite pilot
# Run independently of Notebook 17. Attach only the private BM25 index Dataset,
# enable Internet and select a GPU (T4 is suitable), then Save & Run All.
# No qrels are read. A fixed random sample of 100 qids from train 0001–0500 is
# used; held-out qids 0501–1000 are excluded. Generate descriptions with the
# existing prompt using 3B FP16, 3B INT8 and 7B INT8, sequentially on GPU 0.
# This separates a precision check from the size comparison. Retrieval quality
# must be measured in a later CPU run; fluent output alone is not evidence.

# %%
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
assert torch.cuda.is_available(), 'Select a GPU before Save & Run All'
assert torch.cuda.get_device_capability(0) >= (7, 5), 'Use T4 or newer for INT8'
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
matches = list(INPUT.rglob('queries-train-en.jsonl'))
assert len(matches) == 1, matches
SOURCE = matches[0]
queries = [json.loads(line) for line in SOURCE.open(encoding='utf-8')]
assert len(queries) == 4000
queries.sort(key=lambda row: int(row['query_id']))
pool = queries[:500]
assert [str(row['query_id']) for row in pool] == [f'{i:04d}' for i in range(1, 501)]
sample = sorted(random.Random(42).sample(pool, 100), key=lambda row: int(row['query_id']))
qids = [str(row['query_id']) for row in sample]
assert len(set(qids)) == 100 and all(1 <= int(qid) <= 500 for qid in qids)
print('GPU:', torch.cuda.get_device_name(0), 'visible GPUs:', torch.cuda.device_count(), flush=True)
print('Sample: 100 train queries from 0001–0500; 3 conditions; 300 descriptions', flush=True)
print('Qid hash:', hashlib.sha256('\n'.join(qids).encode()).hexdigest(), flush=True)

# %%
print('Installing generation dependencies...', flush=True)
subprocess.run(['python', '-m', 'pip', 'install', '-q',
                'transformers>=4.45,<5', 'accelerate', 'bitsandbytes>=0.43.1'], check=True)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM = ('You rewrite vague tip-of-the-tongue descriptions into search queries. '
          'Preserve concrete positive clues. Omit names mentioned only as exclusions, '
          'because lexical search may otherwise promote the excluded item. Do not answer '
          'the question or add facts not supported by the description. Output only the rewrite.')
PROMPT = ('Rewrite the description as one concise factual search sentence of at most 50 words. '
          'Remove memories, hedges, and requests for help, but preserve the concrete clues. Description:\n')
CONDITIONS = [
    {'variant': 'qwen3b_fp16_description', 'model': 'Qwen/Qwen2.5-3B-Instruct',
     'revision': 'aa8e72537993ba99e69dfaafa59ed015b17504d1', 'precision': 'fp16'},
    {'variant': 'qwen3b_int8_description', 'model': 'Qwen/Qwen2.5-3B-Instruct',
     'revision': 'aa8e72537993ba99e69dfaafa59ed015b17504d1', 'precision': 'int8'},
    {'variant': 'qwen7b_int8_description', 'model': 'Qwen/Qwen2.5-7B-Instruct',
     'revision': 'a09a35458c702b33eeacc393d103063234e8bc28', 'precision': 'int8'},
]
config = {
    'experiment': 'model-size-train-pilot-v1', 'conditions': CONDITIONS,
    'system_prompt': SYSTEM, 'user_prompt': PROMPT,
    'decoding': {'do_sample': False, 'max_new_tokens': 96},
    'sample_seed': 42, 'sample_size': 100, 'sample_pool': 'train qids 0001–0500',
    'qids': qids, 'qid_sha256': hashlib.sha256('\n'.join(qids).encode()).hexdigest(),
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'quantization': {'load_in_8bit': True, 'llm_int8_threshold': 6.0},
    'device': 'GPU 0, conditions loaded sequentially',
}
config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
(OUT / 'model-size-pilot-config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

# %%
destination = OUT / 'variants-model-size-pilot-train-en.jsonl'
prior_paths = [destination] if destination.is_file() else list(INPUT.rglob(destination.name))
assert len(prior_paths) <= 1, prior_paths
rows = []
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
        assert row['config_sha256'] == config_hash, 'Checkpoint recipe/source differs'
        assert row['qid'] in qids and row['variant'] in {c['variant'] for c in CONDITIONS}
        assert row['text'].strip()
        rows.append(row)
completed = {(row['qid'], row['variant']) for row in rows}
assert len(completed) == len(rows), 'Duplicate checkpoint keys'
recovered = len(rows)
print('Recovered descriptions:', recovered, flush=True)


def rewrite(model, tokenizer, query):
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': PROMPT + query}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True,
                                        add_generation_prompt=True, return_tensors='pt').to('cuda:0')
    assert ids.shape[-1] < 2048, ids.shape[-1]
    with torch.inference_mode():
        generated = model.generate(ids, max_new_tokens=96, do_sample=False,
                                   pad_token_id=tokenizer.eos_token_id)
    output = generated[0, ids.shape[-1]:]
    text = ' '.join(tokenizer.decode(output, skip_special_tokens=True).split())
    assert text, 'Empty model output'
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    return text, int(len(output)), bool(len(output) == 96 and int(output[-1]) not in eos_ids)


started = time.time()
with destination.open('w', encoding='utf-8') as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    f.flush()
    os.fsync(f.fileno())
    for condition in CONDITIONS:
        kind = condition['variant']
        pending = [row for row in sample if (str(row['query_id']), kind) not in completed]
        if not pending:
            print('Already complete:', kind, flush=True)
            continue
        print('Loading', kind, 'pending', len(pending), 'queries...', flush=True)
        tokenizer = AutoTokenizer.from_pretrained(condition['model'], revision=condition['revision'])
        kwargs = {'torch_dtype': torch.float16, 'device_map': {'': 0}}
        if condition['precision'] == 'int8':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
        model = AutoModelForCausalLM.from_pretrained(
            condition['model'], revision=condition['revision'], **kwargs).eval()
        assert model.config._commit_hash == condition['revision']
        print('Loaded', kind, 'memory footprint GB:', round(model.get_memory_footprint() / 1e9, 2), flush=True)
        condition_start = time.time()
        for i, item in enumerate(pending, 1):
            text, count, hit_cap = rewrite(model, tokenizer, item['query'])
            row = {'qid': str(item['query_id']), 'variant': kind, 'text': text,
                   'config_sha256': config_hash, 'output_tokens': count, 'hit_token_cap': hit_cap}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
            rows.append(row)
            completed.add((row['qid'], kind))
            if i == 1 or i % 10 == 0 or i == len(pending):
                print(kind, f'{i}/{len(pending)} newly generated;',
                      f'{(time.time()-condition_start)/60:.1f} min; checkpoint saved', flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

# %%
assert len(rows) == len(completed) == 300
assert completed == {(qid, c['variant']) for qid in qids for c in CONDITIONS}
manifest = {
    'config_sha256': config_hash, 'qid_sha256': config['qid_sha256'],
    'variants_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
    'queries': 100, 'rows': len(rows), 'recovered_rows': recovered,
    'elapsed_minutes_this_run': round((time.time()-started)/60, 2),
    'gpu': torch.cuda.get_device_name(0), 'python': platform.python_version(),
    'packages': {name: version(name) for name in ['torch', 'transformers', 'accelerate', 'bitsandbytes']},
    'variant_counts': dict(Counter(row['variant'] for row in rows)),
    'quality': {c['variant']: {
        'over_50_words': sum(len(r['text'].split()) > 50 for r in rows if r['variant'] == c['variant']),
        'hit_token_cap': sum(r['hit_token_cap'] for r in rows if r['variant'] == c['variant']),
    } for c in CONDITIONS},
    'evaluation': 'No qrels read; paired CPU retrieval required before any improvement claim',
}
(OUT / 'model-size-pilot-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest, indent=2), flush=True)
print('Complete. Download entire output archive and executed notebook.', flush=True)
