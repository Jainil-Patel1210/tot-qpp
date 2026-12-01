# %% [markdown]
# # 16 — LLM query variants for held-out train batch 1
# Attach the private BM25 index Dataset. Use Kaggle GPU with Internet on,
# then Save & Run All. This generates two deterministic rewrites for the same
# held-out train qids 0501–1000. It pins Notebook 05's model revision,
# prompts, decoding, and source order for comparable train/dev candidates.
# No qrels are read. Download both output files when complete.

# %%
import hashlib
import json
import time
from pathlib import Path

import torch
assert torch.cuda.is_available(), 'Select a GPU for this Kaggle run'
matches = list(Path('/kaggle/input').rglob('queries-train-en.jsonl'))
assert len(matches) == 1, matches
SOURCE = matches[0]
OUT = Path('/kaggle/working')
BATCH_ID = 1
BATCH_SIZE = 500
queries = [json.loads(line) for line in SOURCE.open(encoding='utf-8')]
assert len(queries) == 4000
queries.sort(key=lambda item: int(item['query_id']))
batch = queries[BATCH_ID * BATCH_SIZE:(BATCH_ID + 1) * BATCH_SIZE]
assert len(batch) == 500
qids = [str(item['query_id']) for item in batch]
assert qids[0] == '0501' and qids[-1] == '1000'
print('GPU:', torch.cuda.get_device_name(0), 'batch:', BATCH_ID,
      'queries:', len(batch), 'qid range:', qids[0], qids[-1], flush=True)

# %%
import subprocess
subprocess.run(['python', '-m', 'pip', 'install', '-q',
                'transformers>=4.45,<5', 'accelerate'], check=True)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
MODEL_REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float16,
    device_map='auto',
).eval()
assert getattr(model.config, '_commit_hash', None) == MODEL_REVISION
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
    text = tokenizer.decode(generated[0, input_ids.shape[-1]:],
                            skip_special_tokens=True).strip()
    text = ' '.join(text.split())
    if not text:
        raise ValueError('Model returned an empty rewrite')
    return text

# %%
destination = OUT / 'variants-llm-train-batch-01-en.jsonl'
started = time.time()
with destination.open('w', encoding='utf-8') as f:
    for i, item in enumerate(batch, 1):
        qid = str(item['query_id'])
        for kind, instruction in PROMPTS.items():
            text = rewrite(item['query'], instruction)
            f.write(json.dumps({'qid': qid, 'variant': kind, 'text': text},
                               ensure_ascii=False) + '\n')
        if i == 1 or i % 25 == 0:
            f.flush()
            print(f'Generated {i}/500 queries in {(time.time()-started)/60:.1f} min',
                  flush=True)

manifest = {
    'model': MODEL_ID, 'model_revision': MODEL_REVISION,
    'prompt_version': 1,
    'decoding': {'do_sample': False, 'max_new_tokens': 96},
    'batch_id': BATCH_ID, 'batch_size': BATCH_SIZE,
    'first_qid': qids[0], 'last_qid': qids[-1],
    'qid_sha256': hashlib.sha256('\n'.join(qids).encode()).hexdigest(),
    'queries': len(batch), 'rows': len(batch) * len(PROMPTS),
    'variant_types': list(PROMPTS),
    'elapsed_minutes': round((time.time()-started)/60, 2),
}
(OUT / 'llm-variants-train-batch-01-manifest.json').write_text(
    json.dumps(manifest, indent=2))
print('Saved:', destination, destination.stat().st_size, 'bytes')
print(json.dumps(manifest, indent=2))
