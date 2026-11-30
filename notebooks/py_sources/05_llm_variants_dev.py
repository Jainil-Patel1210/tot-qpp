# %% [markdown]
# # 05 — LLM query variants (dev pilot)
# Run this independently of Notebook 04. Attach the private
# `jainilpatel12/tot-en-bm25-index` dataset, enable Internet, and select a GPU
# for Save & Run All. This pilot generates two cached rewrites for each of the
# 500 dev queries. It does not use qrels or retrieval results.

# %%
import json
import time
from pathlib import Path

import torch
assert torch.cuda.is_available(), 'Select a GPU for this Kaggle run'
matches = list(Path('/kaggle/input').rglob('queries-dev-en.jsonl'))
assert len(matches) == 1, matches
SOURCE = matches[0]
OUT = Path('/kaggle/working')
queries = [json.loads(line) for line in SOURCE.open(encoding='utf-8')]
assert len(queries) == 500
print('GPU:', torch.cuda.get_device_name(0), 'queries:', len(queries), flush=True)

# %%
import subprocess
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'transformers>=4.45,<5', 'accelerate'], check=True)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map='auto',
).eval()
MODEL_REVISION = getattr(model.config, '_commit_hash', None)
print('Model:', MODEL_ID, 'revision:', MODEL_REVISION, flush=True)

# %%
SYSTEM = ('You rewrite vague tip-of-the-tongue descriptions into search queries. '
          'Preserve concrete positive clues. Omit names mentioned only as exclusions, '
          'because lexical search may otherwise promote the excluded item. Do not answer '
          'the question or add facts not supported by the description. Output only the rewrite.')
PROMPTS = {
    'llm_keywords': 'Rewrite the description as a concise keyword search query of at most 35 words. Keep distinctive entities, events, dates, and relationships. Description:\n',
    'llm_description': 'Rewrite the description as one concise factual search sentence of at most 50 words. Remove memories, hedges, and requests for help, but preserve the concrete clues. Description:\n',
}

def rewrite(query, instruction):
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': instruction + query},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors='pt',
    ).to(model.device)
    assert input_ids.shape[-1] < 2048, input_ids.shape[-1]
    with torch.inference_mode():
        generated = model.generate(
            input_ids, max_new_tokens=96, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(generated[0, input_ids.shape[-1]:], skip_special_tokens=True).strip()
    text = ' '.join(text.split())
    if not text:
        raise ValueError('Model returned an empty rewrite')
    return text

# %%
destination = OUT / 'variants-llm-dev-en.jsonl'
started = time.time()
with destination.open('w', encoding='utf-8') as f:
    for i, item in enumerate(queries, 1):
        qid = str(item['query_id'])
        for kind, instruction in PROMPTS.items():
            text = rewrite(item['query'], instruction)
            f.write(json.dumps({'qid': qid, 'variant': kind, 'text': text}, ensure_ascii=False) + '\n')
        if i == 1 or i % 25 == 0:
            f.flush()
            print(f'Generated {i}/500 queries in {(time.time()-started)/60:.1f} min', flush=True)

manifest = {
    'model': MODEL_ID, 'model_revision': MODEL_REVISION,
    'prompt_version': 1, 'decoding': {'do_sample': False, 'max_new_tokens': 96},
    'queries': len(queries), 'rows': len(queries) * len(PROMPTS),
    'variant_types': list(PROMPTS), 'elapsed_minutes': round((time.time()-started)/60, 2),
}
(OUT / 'llm-variants-dev-manifest.json').write_text(json.dumps(manifest, indent=2))
print('Saved:', destination, destination.stat().st_size, 'bytes')
print(json.dumps(manifest, indent=2))
