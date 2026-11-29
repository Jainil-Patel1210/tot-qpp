# %% [markdown]
# # Notebook 1 — Build BM25 index for NTCIR-19 ToT (English) + BM25 dev baseline
#
# **Kaggle settings (right sidebar):** Accelerator = **None (CPU)**, Internet = **On**,
# Secrets = `KAGGLE_API_TOKEN` attached (Kaggle Settings → API → Create New Token, copy the token string).
# Also set `KAGGLE_USERNAME` in the config cell below.
#
# **How to run:**
# 1. First run interactively with `TEST_MODE = True` (indexes 200k docs, ~15 min, no upload) to check that every cell works.
# 2. Then set `TEST_MODE = False`, click **Save Version → Save & Run All (Commit)** and close the browser.
#    The run continues in the background (max 12 h). Check the log/output later.
#
# Pipeline: download → convert to Pyserini JSONL → index → delete JSONL → merge to 1 segment
# → sanity check → upload index as a private Kaggle Dataset → BM25 on dev → metrics.

# %%
import os, json, gzip, shutil, time, glob, subprocess, math

TEST_MODE    = True            # True = small dry run (no upload). False = full run.
TEST_LIMIT   = 200_000         # docs indexed in test mode
KAGGLE_USERNAME = "your-kaggle-username"   # <-- EDIT: as shown in your profile URL kaggle.com/<username>
DATASET_SLUG = "tot-en-bm25-index"   # dataset becomes <your-username>/tot-en-bm25-index
RUN_BASELINE = True            # run BM25 on the 500 dev queries at the end
STORE_RAW    = True            # store raw doc text (needed later for reranking). Set False if disk is tight.

WORK   = "/tmp/tot"
DATA   = f"{WORK}/data"
JSONL  = f"{WORK}/jsonl"
INDEX  = f"{WORK}/index"       # this folder is what gets uploaded
OUT    = "/kaggle/working"
THREADS = os.cpu_count()
for d in (DATA, JSONL): os.makedirs(d, exist_ok=True)

T0 = time.time()
def log(msg): print(f"[{(time.time()-T0)/60:6.1f} min] {msg}", flush=True)
log(f"TEST_MODE={TEST_MODE}, threads={THREADS}")

# %% [markdown]
# ## 1. Check the machine (disk, RAM, CPU)
# You need roughly: corpus .gz + JSONL during conversion, then JSONL + index, then 2× index during the merge.
# If `/tmp` has less than ~100 GB free, set `STORE_RAW = False`.

# %%
!df -h /tmp /kaggle/working
!free -g
!nproc

# %% [markdown]
# ## 2. Install Java 21 + Pyserini

# %%
!pip install -q pyserini install-jdk

import jdk
existing = glob.glob("/tmp/jdk/jdk-21*")
java_home = existing[0] if existing else jdk.install("21", path="/tmp/jdk")
os.environ["JAVA_HOME"] = java_home
os.environ["PATH"] = f"{java_home}/bin:" + os.environ["PATH"]
!java -version
log("Java + Pyserini ready")

# %% [markdown]
# ## 3. Download data from Zenodo (with md5 check)

# %%
FILES = {
    # name: (url, md5)
    "corpus-en.jsonl.gz":     ("https://zenodo.org/records/18777084/files/corpus-en.jsonl.gz",     "3229923fdbc4151fc6911085265713f4"),
    "queries-train-en.jsonl": ("https://zenodo.org/records/18777084/files/queries-train-en.jsonl", "f9e3c5e5acbaedb28aa112cef6306c12"),
    "qrels-train-en.txt":     ("https://zenodo.org/records/18777084/files/qrels-train-en.txt",     "bc8c154d45d6e1583d79e20f8305c449"),
    "queries-dev-en.jsonl":   ("https://zenodo.org/records/18777084/files/queries-dev-en.jsonl",   "a1e27e3e85b5521cd4ee76f903f594b1"),
    "qrels-dev-en.txt":       ("https://zenodo.org/records/18777084/files/qrels-dev-en.txt",       "e4cf9ee4e53be21f90f154fc21cbbe20"),
    "queries-test-en.jsonl":  ("https://zenodo.org/records/18482680/files/queries-test-en.jsonl",  "b1a52f75800c17af054d63e7d9f2fa63"),
}

# If Notebook 0's output is attached as input, link those files instead of downloading again.
for name in FILES:
    found = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if found and not os.path.exists(f"{DATA}/{name}"):
        os.symlink(found[0], f"{DATA}/{name}")
        print("using attached input:", found[0])

for name, (url, md5) in FILES.items():
    path = f"{DATA}/{name}"
    if not os.path.exists(path):
        log(f"downloading {name}")
        # visible progress (one line per ~1 GB); -c resumes a partial download
        get_ipython().system(f"wget -c --progress=dot:giga -O {path} {url}")
    got = subprocess.run(["md5sum", path], capture_output=True, text=True).stdout.split()[0]
    status = "OK" if got == md5 else f"MISMATCH (got {got})"
    print(f"{name:26s} {os.path.getsize(path)/1e9:7.2f} GB  md5 {status}")
    assert got == md5, f"md5 mismatch for {name} — delete it and re-run this cell"
!df -h /tmp

# %% [markdown]
# ## 4. Look at the data (do this once by eye!)

# %%
with gzip.open(f"{DATA}/corpus-en.jsonl.gz", "rt", encoding="utf-8") as f:
    first = json.loads(next(f))
print("corpus keys:", list(first.keys()))
print({k: (v[:200] if isinstance(v, str) else v) for k, v in first.items()})

with open(f"{DATA}/queries-dev-en.jsonl") as f:
    q = json.loads(next(f))
print("\nquery keys:", list(q.keys()))
print(q["query"][:600])
!head -3 {DATA}/qrels-dev-en.txt

# %% [markdown]
# ## 5. Convert corpus → Pyserini JSONL (`id`, `contents` = title + text)
# Written as several shards so indexing can use all CPU threads.

# %%
N_SHARDS = max(THREADS * 2, 4)
outs = [open(f"{JSONL}/part-{i:02d}.jsonl", "w", encoding="utf-8") for i in range(N_SHARDS)]
n = 0
with gzip.open(f"{DATA}/corpus-en.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        doc_id = str(d.get("doc_id", d.get("id")))
        contents = (d.get("title") or "") + "\n" + (d.get("text") or "")
        outs[n % N_SHARDS].write(json.dumps({"id": doc_id, "contents": contents}, ensure_ascii=False) + "\n")
        n += 1
        if n % 500_000 == 0: log(f"converted {n:,} docs")
        if TEST_MODE and n >= TEST_LIMIT: break
for o in outs: o.close()
log(f"converted {n:,} docs total")

gz = f"{DATA}/corpus-en.jsonl.gz"
if not TEST_MODE and not os.path.islink(gz):  # downloaded copy: delete to free disk (attached input is read-only, keep it)
    os.remove(gz)
    log("deleted corpus .gz to free disk")
!df -h /tmp

# %% [markdown]
# ## 6. Build the Lucene index
# Positions + docvectors are needed later for RM3 and the Clarity QPP predictor.

# %%
raw_flag = "--storeRaw" if STORE_RAW else ""
cmd = (f"python -m pyserini.index.lucene --collection JsonCollection --input {JSONL} "
       f"--index {INDEX} --generator DefaultLuceneDocumentGenerator --threads {THREADS} "
       f"--storePositions --storeDocvectors {raw_flag}")
log("indexing: " + cmd)
!{cmd}
log("indexing done")
shutil.rmtree(JSONL)          # free disk before the merge
!du -sh {INDEX}
!df -h /tmp

# %% [markdown]
# ## 7. Merge the index into one segment
# Kaggle allows max 50 top-level files per dataset; a multi-segment index has hundreds of files.
# One segment = ~10–15 files, and slightly faster search.

# %%
import jnius_config                                   # JVM options must be set before the JVM starts
if not jnius_config.vm_running:
    jnius_config.add_options("-Xmx20g")
from pyserini.search.lucene import LuceneSearcher   # starts the JVM with Anserini on the classpath
from jnius import autoclass

File              = autoclass("java.io.File")
FSDirectory       = autoclass("org.apache.lucene.store.FSDirectory")
IndexWriter       = autoclass("org.apache.lucene.index.IndexWriter")
IndexWriterConfig = autoclass("org.apache.lucene.index.IndexWriterConfig")
OpenMode          = autoclass("org.apache.lucene.index.IndexWriterConfig$OpenMode")

log(f"files before merge: {len(os.listdir(INDEX))}")
directory = FSDirectory.open(File(INDEX).toPath())
cfg = IndexWriterConfig()
cfg.setOpenMode(OpenMode.APPEND)
writer = IndexWriter(directory, cfg)
writer.forceMerge(1)
writer.close()
directory.close()
lock = os.path.join(INDEX, "write.lock")
if os.path.exists(lock): os.remove(lock)
log(f"files after merge: {len(os.listdir(INDEX))}")
!du -sh {INDEX}

# %% [markdown]
# ## 8. Sanity check

# %%
searcher = LuceneSearcher(INDEX)
print("docs in index:", searcher.num_docs)
for h in searcher.search("museum of work sweden", k=3):
    print(h.docid, round(h.score, 2))

# %% [markdown]
# ## 9. Upload the index (+ queries/qrels) as a private Kaggle Dataset
# Skipped in test mode.

# %%
if not TEST_MODE:
    assert KAGGLE_USERNAME != "your-kaggle-username", "set KAGGLE_USERNAME in the config cell"
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    os.environ["KAGGLE_API_TOKEN"] = sec.get_secret("KAGGLE_API_TOKEN")   # new-style token
    os.environ["KAGGLE_USERNAME"]  = KAGGLE_USERNAME

    for name in FILES:                      # queries + qrels go with the index
        if name.endswith((".jsonl", ".txt")):
            shutil.copy(f"{DATA}/{name}", INDEX)

    n_files = len(os.listdir(INDEX))
    print("files to upload:", n_files)
    assert n_files <= 49, "too many files for a Kaggle dataset — merge didn't reduce segments"

    meta = {"title": "NTCIR-19 ToT EN BM25 index",
            "id": f"{os.environ['KAGGLE_USERNAME']}/{DATASET_SLUG}",
            "licenses": [{"name": "CC-BY-4.0"}]}
    with open(f"{INDEX}/dataset-metadata.json", "w") as f: json.dump(meta, f)

    !pip install -q -U kaggle
    log("uploading (private dataset)...")
    !kaggle datasets create -p {INDEX}
    log("upload command finished — check kaggle.com/datasets for processing status")
else:
    print("TEST_MODE: skipping upload")

# %% [markdown]
# ## 10. BM25 baseline on the 500 dev queries
# With a single relevant document at rank $r$:
# $\mathrm{RR} = 1/r$, $\mathrm{DCG} = 1/\log_2(r+1)$, $\mathrm{Success@}k = \mathbb{1}[r \le k]$ (all 0 if not retrieved in top 1000).
# In TEST_MODE the numbers are meaningless (most relevant pages aren't indexed) — this only tests the code.

# %%
def load_queries(path):
    with open(path) as f:
        return {str(j["query_id"]): j["query"] for j in map(json.loads, f)}

def load_qrels(path):
    qrels = {}
    with open(path) as f:
        for line in f:
            qid, _, did, rel = line.split()
            if int(rel) > 0: qrels[qid] = did
    return qrels

def search_all(searcher, queries, k=1000, batch=16):
    """Search in small batches and keep only (docid, score): each Pyserini hit also loads the
    full stored document, so holding 500 x 1000 hits at once exhausts Java memory."""
    items = list(queries.items())
    res = {}
    for i in range(0, len(items), batch):
        chunk = dict(items[i:i + batch])
        try:
            hits = searcher.batch_search(list(chunk.values()), list(chunk), k=k, threads=THREADS)
        except Exception as e:           # e.g. too many clauses on a very long query
            print("batch failed, per-query fallback:", e)
            hits = {}
            for qid, t in chunk.items():
                try:
                    hits[qid] = searcher.search(t, k=k)
                except Exception:
                    hits[qid] = searcher.search(" ".join(t.split()[:300]), k=k)
        for qid, hs in hits.items():
            res[qid] = [(h.docid, h.score) for h in hs]
        del hits
        if (i // batch) % 8 == 0: log(f"  searched {min(i + batch, len(items))}/{len(items)}")
    return res

def evaluate(results, qrels):
    rows = []
    for qid, rel in qrels.items():
        ranked = [d for d, _ in results.get(qid, [])]
        r = ranked.index(rel) + 1 if rel in ranked else None
        rows.append({"qid": qid, "rank": r,
                     "RR": 1/r if r else 0.0,
                     "DCG": 1/math.log2(r+1) if r else 0.0,
                     "S@1": float(bool(r and r <= 1)), "S@10": float(bool(r and r <= 10)),
                     "S@100": float(bool(r and r <= 100)), "S@1000": float(bool(r))})
    agg = {m: sum(x[m] for x in rows)/len(rows) for m in ["DCG", "RR", "S@1", "S@10", "S@100", "S@1000"]}
    return agg, rows

def write_run(results, path, run_id):
    with open(path, "w") as f:
        for qid, hits in results.items():
            for i, (docid, score) in enumerate(hits, 1):
                f.write(f"{qid} Q0 {docid} {i} {score:.4f} {run_id}\n")

if RUN_BASELINE:
    dev_q = load_queries(f"{DATA}/queries-dev-en.jsonl")
    dev_qrels = load_qrels(f"{DATA}/qrels-dev-en.txt")
    searcher = LuceneSearcher(INDEX)
    searcher.set_bm25(0.9, 0.4)
    log(f"searching {len(dev_q)} dev queries")
    res = search_all(searcher, dev_q)
    log("search done")
    agg, rows = evaluate(res, dev_qrels)
    print(json.dumps({k: round(v, 4) for k, v in agg.items()}, indent=2))

    write_run(res, f"{OUT}/bm25-dev.run", "bm25")
    with open(f"{OUT}/bm25-dev-metrics.json", "w") as f: json.dump(agg, f, indent=2)
    with open(f"{OUT}/bm25-dev-perquery.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    log("saved run + metrics to /kaggle/working")
