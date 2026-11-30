# %% [markdown]
# # 03 — Rule-based query variants
# Attach the private `jainilpatel12/tot-en-bm25-index` dataset. Use Kaggle CPU
# with Internet enabled. Save & Run All. The notebook writes train/dev JSONL
# under `/kaggle/working`; each query has four named variants.

# %%
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

matches = list(Path('/kaggle/input').rglob('queries-dev-en.jsonl'))
assert len(matches) == 1, f'Expected one attached ToT dataset; found {matches}'
DATA = matches[0].parent
assert (DATA / 'queries-train-en.jsonl').exists()
OUT = Path('/kaggle/working')
print('Input:', DATA)

# %%
# Use the project's versioned rule implementation; record the exact commit.
REPO = Path('/tmp/tot-qpp-source')
if not (REPO / '.git').exists():
    subprocess.run([
        'git', 'clone', '-q', '--depth', '1',
        'https://github.com/Jainil-Patel1210/tot-qpp.git', str(REPO),
    ], check=True)
revision = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
sys.path.insert(0, str(REPO / 'src'))
from totqpp.variants.rules import variants
print('Rule code commit:', revision)

# %%
def generate(split, expected_queries):
    source = DATA / f'queries-{split}-en.jsonl'
    destination = OUT / f'variants-{split}-en.jsonl'
    query_ids = set()
    counts = Counter()
    duplicates = 0
    with source.open(encoding='utf-8') as src, destination.open('w', encoding='utf-8') as dst:
        for line in src:
            item = json.loads(line)
            qid = str(item['query_id'])
            assert qid not in query_ids, qid
            query_ids.add(qid)
            rows = variants(qid, item['query'])
            assert len(rows) == 4 and all(row['text'] for row in rows)
            duplicates += len(rows) - len({row['text'] for row in rows})
            for row in rows:
                dst.write(json.dumps(row, ensure_ascii=False) + '\n')
                counts[row['variant']] += 1
    assert len(query_ids) == expected_queries, (split, len(query_ids))
    print(split, 'queries:', len(query_ids), 'rows:', sum(counts.values()),
          'duplicate texts:', duplicates, 'variant counts:', dict(counts))
    print('Saved:', destination, destination.stat().st_size, 'bytes')
    return destination, {'queries': len(query_ids), 'rows': sum(counts.values()),
                         'duplicate_texts': duplicates, 'variant_counts': dict(counts)}

train_path, train_summary = generate('train', 4000)
dev_path, dev_summary = generate('dev', 500)
(OUT / 'rule-variants-manifest.json').write_text(json.dumps({
    'git_commit': revision, 'train': train_summary, 'dev': dev_summary,
}, indent=2))

# %%
with dev_path.open(encoding='utf-8') as f:
    for _, line in zip(range(4), f):
        row = json.loads(line)
        print(row['qid'], row['variant'], '=>', row['text'][:220])
