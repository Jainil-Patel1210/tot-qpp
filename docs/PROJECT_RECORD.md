# QPP-Based Query Variant Selection for Tip-of-the-Tongue Retrieval

**Project record, from topic selection to the first full index build**

IT550 Information Retrieval (Prof. Sandip Modha), Dhirubhai Ambani University, 2026-27

Author: Jainil Patel (individual project)

Prepared: 22 November 2026, covering work done between 1 October and 5 November 2026

[TOC]

---

## 1. At a glance

**One-sentence summary.** For a long, vague "tip-of-the-tongue" query, we generate several rewritten versions (variants) and use query performance prediction (QPP) to choose the variant most likely to retrieve the one correct Wikipedia page, without running every variant first. We test this on the NTCIR-19 Tip-of-the-Tongue data and add a supervised selector on top of the unsupervised QPP methods from a SIGIR 2026 paper.

**Status updated 30 November 2026 from the exported Kaggle notebooks and dataset screenshots.**

| Item | Status |
|---|---|
| Topic chosen, idea form submitted (1 Oct) | Done |
| Project brief written (13 Oct) | Done |
| Compute platform decided (Kaggle first, laptop for code, Colab as backup) | Done |
| NTCIR-19 English data downloaded and checksum-verified on Kaggle | Done |
| Index pipeline tested end to end on a 200k-page sample | Done (passed) |
| Full index: all 6,407,814 pages indexed | Done (0 errors, 30 min 34 s) |
| Full-run steps after indexing: segment merge, dataset upload, BM25 dev baseline | Done; see section 8.4 |
| GitHub repository structure and starter code | Done (files in the zip) |
| Variants, QPP features, selector, experiments RQ1 to RQ4, report | Not started in this conversation |

> **How to read this document.** Sections 2 to 7 are the plan: what the project is, why it was chosen, what will be built, and what runs where. Sections 8 to 10 are the record of what was actually done, what went wrong, and which files exist. Sections 11 to 14 are the formulas, timeline, risks and next steps.

---

## 2. How the topic was selected

### 2.1 Constraints from the course

- IT550 has one exam, so the **project carries a large share of the grade**. It must be research-level, not a lab exercise.
- Professor's guidance: choose a **recent** problem from a high-quality IR venue (SIGIR, CLEF, NTCIR, ICTIR, FIRE), **not an old (about 2020) problem**, and **do not base it on TREC**.
- Compute is **mostly CPU**. A 12 GB VRAM GPU can be requested but is not guaranteed.
- Working individually. Idea form submitted on **1 October 2026**.

### 2.2 Options considered

| Option | Verdict | Reason |
|---|---|---|
| **Tip-of-the-Tongue (NTCIR-19) + QPP** | **Chosen** | Recent, not TREC, one relevant document per query gives clean and cheap labels, extends a SIGIR 2026 paper, and the supervised selector is a genuine addition. |
| CheckThat! 2026 Task 1 | Not chosen | A safe, CPU-light option that was considered but not selected over the ToT idea. |
| LongEval-Sci 2026 | Backup only | Noisy click-based relevance labels. |
| LongEval-RAG | Not chosen | Considered and rejected (no detailed reason was recorded). |
| Plain QPP on TREC-RAG | Rejected | Uses TREC, and the corpus (138 M passages) is infeasible on this hardware. |

### 2.3 The professor's likely questions, and the answers

- *"The base paper used TREC data?"* Only the **method** is borrowed. All experiments run on NTCIR data, and that move is the extension.
- *"Tip-of-the-Tongue was a TREC track?"* It was (2023 to 2025). We use the **NTCIR-19 edition**, which has a new multilingual dataset.

---

## 3. Background

### 3.1 Tip-of-the-Tongue (ToT) retrieval

A user remembers something (a movie, book, game, place) but cannot recall its name. They write a long, vague and partly wrong description, for example: *"90s film, maybe Russian, NOT a cartoon, strange winter scenes..."* The system must return the single correct Wikipedia page from millions. Typical difficulties: hedging ("I think", "maybe"), explicit negations, false memories, and comparisons to other works ("like Stalker meets Alphaville").

### 3.2 Query performance prediction (QPP)

QPP estimates how well a query will perform **without relevance judgments**. *Pre-retrieval* predictors use only the query and corpus statistics (for example term rarity). *Post-retrieval* predictors also look at the retrieved results (for example how spread out the top scores are).

### 3.3 The base paper

*Can QPP Choose the Right Query Variant? Evaluating Query Variant Selection for RAG Pipelines*, Arabzadeh, Drozdov, Bendersky and Zaharia, **SIGIR 2026** (arXiv 2604.22661; code at github.com/Narabzad/QPP-4-RAG).

- Their setup: TREC-RAG 2024, 56 queries, 138 M passages, 30 GPT-4o variants per query, BM25 and a dense retriever, nine post-retrieval and several pre-retrieval predictors.
- Their findings: QPP-based selection beats both the original query and the best single reformulation method. Cheap pre-retrieval predictors (for example the maximum IDF) often match post-retrieval ones. Correlation is a poor proxy for selection quality. A large gap to the oracle remains.

### 3.4 What this project changes

1. **Move the idea off TREC** onto the **NTCIR-19 ToT** task: retrieval only, exactly one relevant page per query.
2. **Add a supervised selector** (a LightGBM ranker over QPP features and variant type), which the paper does not have.
3. Treat a negative QPP result as a legitimate, reportable finding, since QPP reliability is actively debated.

---

## 4. Dataset: NTCIR-19 Tip-of-the-Tongue (2026)

| Item | Value |
|---|---|
| Corpus (English) | **6,407,814** Wikipedia pages; fields `id`, `url`, `title`, `text` |
| Training queries | 4,000 with qrels |
| Dev queries | 500 with qrels (**results are reported on dev**) |
| Test queries | 500, qrels not public |
| Other languages | zh 1.38 M, ja 1.39 M, ko 648 K pages (possible extension, RQ4) |
| Task | Return a ranked list of 1,000 Wikipedia page ids per query |
| Primary metric | DCG; also reciprocal rank (RR) and success@k |
| Query format | JSONL with `query_id` and `query` |
| Qrels format | `qid 0 docid rel` (one relevant page per query) |
| Run format | `qid Q0 docid rank score run_id` |

Sources: guidelines at ntcir-tot.github.io/guidelines; data at zenodo.org/records/18777084 (test queries come from record 18482680); an `ir_datasets` fork at github.com/NTCIR-ToT/ir_datasets.

**Downloaded file sizes (verified by MD5):** `corpus-en.jsonl.gz` is 7.47 GB; the query and qrels files are a few MB in total.

---

## 5. Research questions

| | Question |
|---|---|
| **RQ1** | Do reformulated variants of ToT queries beat the original query, and how large is the **oracle gap** (the gain if we always picked the best variant)? |
| **RQ2** | Can unsupervised pre- and post-retrieval QPP pick the best variant per query? Do the SIGIR 2026 findings transfer to ToT? |
| **RQ3** (main contribution) | Does a **supervised selector** close more of the oracle gap than any single QPP predictor? |
| **RQ4** (extension) | Selection versus fusion of the top variants (reciprocal rank fusion); transfer to Japanese or Korean. |

---

## 6. Method and pipeline

**Design rule: generate every LLM output once, cache it to disk, and run everything downstream on CPU.**

| Step | What happens | Output |
|---|---|---|
| 1. Index | Build a BM25 Lucene index (Pyserini) over all English pages, storing positions, document vectors and raw text. | Index dataset |
| 2. Baselines | BM25 and BM25+RM3 on the original queries; read about 20 queries by hand for error analysis. | Baseline runs, notes |
| 3. Variants | **Rule-based** (CPU): keyword extraction, removing hedging clauses, title plus first sentence, RM3 expansion. **LLM-based** (GPU): keyword rewrite, "guess the title" (Query2Doc style), drop likely-false details, entity list. | Cached JSONL |
| 4. Retrieval per variant | Retrieve the top 1,000 for every variant; compute the true RR and DCG of each variant. | Per-variant runs and labels |
| 5. QPP features | Pre-retrieval: IDF, SCQ, ICTF, SCS. Post-retrieval: NQC, WIG, SMV, Clarity. Reuse the QPP-4-RAG implementations where possible. | Feature table |
| 6. Selection | (a) Unsupervised: pick the variant with the highest predicted score. (b) **Supervised:** LightGBM ranker over variants per query, trained on the 4,000 training queries. | Selected variant per query |
| 7. Optional | Cross-encoder rerank of the top 100; fusion of the best variants. | Extra runs |
| 8. Analysis | Oracle gap, significance tests, failure analysis. | Tables, plots |

**Evaluation.** Retrieval: DCG (primary), MRR, success@10 and @100 on dev. Selection: gain over the original query, **percentage of the oracle gap closed**, best-variant accuracy, within-query Kendall's tau. Significance: paired Wilcoxon signed-rank with Bonferroni correction. Formulas are in section 11.

---

## 7. Compute plan: what runs where

### 7.1 Platforms compared

| | Kaggle notebooks | Google Colab (free) | Your laptop |
|---|---|---|---|
| GPU | Weekly quota, commonly about 30 h (it floats); dual T4 (2 x 16 GB) or P100; 12 h per session | Dynamic quota, roughly 15 to 30 GPU hours per week; one T4 (16 GB) | Not assumed |
| CPU session | 12 h. Observed in our session: **4 cores, 31 GB RAM** | About 12.7 GB RAM | Your hardware |
| Disk | About 20 GB persistent in `/kaggle/working`; large scratch in `/tmp` (we saw about 967 GB free, shared host disk, **wiped when the session ends**); a dataset may be up to 200 GB, with at most 50 top-level files | About 70 GB, wiped at session end; Drive reads are slow | Your disk |
| Survives closing the browser | **Yes, for a committed run** | Not reliably | n/a |
| Private datasets | Yes (reusable as read-only inputs) | Via Drive | n/a |

The Kaggle dataset limit was 200 GB in Kaggle's own documentation summary; an older forum post said 100 GB. Our index (25 GB) is far below either.

### 7.2 Assignment of each step

| Step | Platform | Hardware | Why |
|---|---|---|---|
| Data download | Kaggle, **committed run** | CPU | Needs internet; run once; output reused as an input |
| Index build | Kaggle, committed run | CPU, 4 cores, 31 GB | 25 GB index needs lots of scratch disk; one-time job |
| BM25, RM3, baselines | Kaggle | CPU | Index is attached as a read-only dataset |
| Rule-based variants | Kaggle or laptop | CPU | Cheap |
| **LLM variants** | **Kaggle GPU** (Colab T4 as backup; the 12 GB university GPU if granted) | GPU | The only GPU-heavy step; roughly 18,000 generations (4,500 queries times 4 variant types, an estimate) |
| Retrieval per variant, QPP features | Kaggle | CPU | Needs the index |
| Selector (LightGBM) and analysis | Laptop or Kaggle | CPU | Small feature tables |
| Code, git, report writing, small result files | **Laptop** | CPU | Only code and small results go into git |

**What stays out of git:** the corpus, the index, run files and model weights. They live on Zenodo and Kaggle, and the README says where to get them.

---

## 8. What was done: the record

### 8.1 Timeline of events

| Date (IST) | Event |
|---|---|
| 1 Oct 2026 | Project idea form submitted: ToT retrieval plus QPP, individually. |
| 13 Oct | Full project brief written and saved as `claude/project-brief.md`. First step defined: set up, download data, build the BM25 index and get a baseline number. |
| 4 Nov | Compared Kaggle, Colab and laptop. Checked Kaggle limits. Chose a **Kaggle-first** plan and decided to build the index once and store it as a private Kaggle dataset. Notebook 1 written. |
| 4 Nov | Kaggle account set up. Kaggle now issues a single **API token** instead of `kaggle.json`; the notebook was changed accordingly. |
| 4 Nov | GitHub repository structure and starter code created. |
| 4 to 5 Nov | Interactive sessions repeatedly dropped during the slow Zenodo download. Solved by a separate **committed download notebook** (Notebook 0). |
| 5 Nov | Notebook 0 succeeded: 7.47 GB downloaded in about 10.5 minutes, all MD5 checks passed. |
| 5 Nov | Notebook 1 test run hit a Java out-of-memory error during search; fixed (section 8.3). Test then passed. |
| 5 Nov | Full run started. Conversion of 6.4 M pages, then indexing: **6,407,814 pages indexed, 0 errors, 30 min 34 s; index size 25 GB.** |
| 5 Nov | Full run completed: merge to 20 files, 6,407,814 documents checked, 25 files uploaded to a private Kaggle dataset, and BM25 evaluated on 500 dev queries. Verified from the exported notebook and dataset screenshots on 30 Nov. |

### 8.2 Decisions and the reasons

| # | Decision | Reason |
|---|---|---|
| D1 | Topic: ToT plus QPP on NTCIR-19 | Meets every constraint (recent, non-TREC, complex, CPU-friendly). |
| D2 | English subset first | Largest, matches the base paper's language; ja and ko are an optional extension. |
| D3 | BM25 with Pyserini and Lucene | Standard, fast on CPU, and the SIGIR 2026 paper uses BM25. |
| D4 | Kaggle first, laptop for code, Colab as GPU backup | Fixed visible GPU quota, large scratch disk, and committed runs survive a closed browser. |
| D5 | Build the index once, save it as a **private Kaggle dataset** | Later notebooks attach it instantly; no re-indexing. |
| D6 | Merge the index to one segment | Kaggle datasets allow at most 50 top-level files; a multi-segment Lucene index has hundreds. |
| D7 | Store positions, document vectors and raw text in the index | RM3, Clarity and later reranking need them; rebuilding later would cost hours. |
| D8 | Download once in a committed notebook, reuse its output | Interactive sessions drop when idle, and the first attempt ran at about 2 MB/s. |
| D9 | Search in batches of 16 and give Java a 20 GB heap | Fixed the out-of-memory error. |
| D10 | Private GitHub repo with code and small results only | Reproducibility, version history, later portfolio value. |

### 8.3 Problems met and how each was fixed

| Problem | Cause | Fix |
|---|---|---|
| No `kaggle.json` option in Kaggle settings | Kaggle now issues one API token | Store it as the secret `KAGGLE_API_TOKEN`; set `KAGGLE_USERNAME` in the notebook config. |
| "Draft Session Error", "are you still there?" during download | Idle interactive sessions are shut down; plain `wget -q` showed no progress | Moved the download to a committed run (Notebook 0) with visible progress and automatic retries. |
| Download seemed stuck | Quiet `wget`, slow Zenodo at that moment (about 2 MB/s) | Committed run later ran at about 11.8 MB/s and finished in about 10.5 min. |
| Committed run showed no output in the editor | Output appears in the **Logs** tab until the run ends | Read progress in Logs. |
| Run showed "Running" after the last cell finished | Kaggle was saving the output and converting the notebook | Wait for "Successful" or "Error". |
| "Could not set resource monitoring" | Cosmetic message in the Kaggle editor | Ignored; not an error in the code. |
| `java.lang.OutOfMemoryError: Java heap space` during BM25 on the 500 dev queries | 500 queries times 1,000 hits, each loading a full stored Wikipedia page | Search in batches of 16, keep only `(docid, score)`, set `-Xmx20g`, and **restart the session** (the JVM heap is fixed at first start). |

### 8.4 Results so far

**Test run (200,000 pages only, `TEST_MODE = True`), BM25 with k1 = 0.9 and b = 0.4, 500 dev queries:**

| DCG | RR | S@1 | S@10 | S@100 | S@1000 |
|---|---|---|---|---|---|
| 0.0085 | 0.0051 | 0.004 | 0.006 | 0.016 | 0.028 |

These numbers are **not a baseline**. The test index holds only 200,000 of 6,407,814 pages (about 3.1%), so for roughly 97% of queries the correct page is not in the index at all, capping S@1000 near 0.031. The observed 0.028 is just below that ceiling, which indicates that document ids, qrels and the evaluation code are aligned. That is what the test was for.

**Full run:**

| Stage | Observed |
|---|---|
| Download (Notebook 0) | 7.47 GB, about 10.5 min, all MD5 checks OK |
| Conversion to Pyserini JSONL | Roughly 10 min for 6.4 M pages (about 600 K pages per minute; the log showed 4.0 M pages at 8.2 min and 6.0 M at 11.9 min into the run) |
| Indexing | **6,407,814 indexed, 0 unindexable, 0 empty, 0 skipped, 0 errors**, 30 min 34 s on 4 threads |
| Index size | 25 GB; about 940 GB of scratch disk still free |
| Merge, sanity check, upload, BM25 baseline | Confirmed from the exported full-run notebook and Kaggle dataset screenshots; see below |

**Full-run verification.** The exported full-run notebook has `TEST_MODE=False`, saved outputs through the final metrics cell, and no recorded cell errors. The screenshots show the private Kaggle dataset and its files.

| Check | Expected | Your result |
|---|---|---|
| `files after merge:` | about 10 to 20 | 20 (135 before merge) |
| `docs in index:` | 6407814 | 6407814 |
| `files to upload:` | 49 or fewer | 25 |
| Dataset `tot-en-bm25-index` under Your Work, Datasets (private) | Exists | Version 1, 26.49 GB, private |
| Run completion | Final metrics cell ran without recorded errors | Completed; Kaggle status badge not shown in the supplied screenshots |
| **BM25 dev baseline** (`bm25-dev-metrics.json`) | DCG, RR, S@1, S@10, S@100, S@1000 | 0.0728, 0.0371, 0.026, 0.064, 0.134, 0.288 |

If the run failed after indexing, the index in `/tmp` is lost when the session ends. Re-running should cost roughly 1 to 1.5 hours (an estimate), because the download is no longer needed and the conversion plus indexing took about 44 minutes of notebook time.

---

## 9. Files created

### 9.1 Standalone notebooks (Kaggle)

| File | Purpose | Run as |
|---|---|---|
| `00_download_data.ipynb` (source `nb0_download.py`) | Downloads the English corpus, train, dev and test queries, and train and dev qrels from Zenodo with up to 5 retries and MD5 verification. Output is about 7.5 GB. | Kaggle **commit**, CPU, internet on, about 10 to 60 min |
| `01_build_index.ipynb` (source `nb1_build_index.py`) | 22 cells. Checks the machine, installs Java 21 and Pyserini, reads the attached download output, converts the corpus, builds the Lucene index, merges to one segment, sanity-checks it, uploads the index as a private Kaggle dataset, runs BM25 on dev and writes run, metrics and per-query files. | Test: `TEST_MODE = True` (about 6 min). Full: `TEST_MODE = False` as a commit |

**Notebook 1 settings.**

| Setting | Value |
|---|---|
| `TEST_MODE` | True for the 200,000-page dry run; False for the full run |
| `TEST_LIMIT` | 200,000 |
| `KAGGLE_USERNAME` | your Kaggle username (the dataset becomes `<username>/tot-en-bm25-index`) |
| `STORE_RAW` | True (keeps raw text; set False if disk is tight) |
| Index flags | `--storePositions --storeDocvectors --storeRaw`, threads equal to CPU count |
| BM25 parameters | k1 = 0.9, b = 0.4 |
| Java heap | `-Xmx20g` |
| Search | batches of 16 queries, depth 1,000 |
| Kaggle sidebar | Accelerator **None**, Internet **On**, secret `KAGGLE_API_TOKEN`, input `tot-00-download` |
| Outputs | `/kaggle/working/bm25-dev.run`, `bm25-dev-metrics.json`, `bm25-dev-perquery.jsonl` |

### 9.2 The GitHub repository (`tot-qpp/`)

```
tot-qpp/
  README.md                 problem, RQs, data, reproduce table, results table
  .gitignore                keeps data, indexes, runs, tokens out of git
  requirements.txt          pyserini, numpy, pandas, scipy, lightgbm, pyyaml, tqdm
  pyproject.toml            lets notebooks install the package with pip
  configs/paths.yaml        Kaggle dataset and file paths, BM25 parameters
  notebooks/
    00_download_data.ipynb
    01_build_index.ipynb
    py_sources/             plain-Python copies of both notebooks
  src/totqpp/
    data.py                 load_queries, load_qrels, load_run, write_run
    evaluate.py             rank_of, per_query, aggregate, evaluate,
                            paired_wilcoxon, oracle_gap_closed
    retrieval.py            set_java_heap, get_searcher, search_all, docids
    variants/  qpp/         empty packages, to be filled
  results/.gitkeep          small outputs only (metrics, tables, plots)
  docs/
    notes.md                experiment log
    error_analysis.md       template for query and failure analysis
    PROJECT_RECORD.md/.pdf  this document
```

**Unit check done:** the metrics code was run on a small made-up example and gave the expected values.

### 9.3 Files in Claude's workspace

`nb0_download.py/.ipynb`, `nb1_build_index.py/.ipynb`, and the earlier `tot-qpp.zip`. All of them are included in or superseded by `tot-qpp-complete.zip`.

---

## 10. How to reproduce what exists

1. **Kaggle account.** Verify the phone number (needed for internet in notebooks). Create an API token under Settings, API.
2. **Notebook 0.** Import `00_download_data.ipynb`. Internet on, accelerator none. Click Save Version, then Save & Run All (Commit). Wait for "Successful" and `ALL DONE` in Logs. Rename it `tot-00-download`.
3. **Notebook 1 test.** Import `01_build_index.ipynb`. Add Input, Your Work, Notebooks, choose `tot-00-download`. Add the secret `KAGGLE_API_TOKEN`. Set `KAGGLE_USERNAME`. Run with `TEST_MODE = True`.
4. **Notebook 1 full.** Set `TEST_MODE = False`. Save & Run All (Commit). Read Logs. Indexing finished 44 minutes into the run; the merge, upload and baseline add more (a total of about 2 to 3 hours is an estimate).
5. **Repository.** Unzip, run `git init`, commit, add the remote and push to a private repo. Run `git status` before each commit: no `.gz`, index or `.run` files should appear.

**Lessons for every future notebook:** use committed runs for anything longer than about 15 minutes; checkpoint outputs; keep the Java heap set before the first Pyserini import; never hold many hits in memory.

---

## 11. Formulas

**BM25** (Lucene implementation, k1 = 0.9, b = 0.4):

$$\mathrm{BM25}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\left(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\right)}$$

**Retrieval metrics.** ToT has one relevant page per query. With the relevant page at rank $r$ (all metrics are 0 if it is not in the top 1,000):

$$\mathrm{DCG}=\frac{1}{\log_2(r+1)},\qquad \mathrm{RR}=\frac{1}{r},\qquad \mathrm{Success@}k=\mathbb{1}[\,r\le k\,]$$

**Oracle and selection quality.** Let $M_{\mathrm{orig}}$ be the mean metric of the original query, $M_{\mathrm{sel}}$ that of the selected variant, and $M_{\mathrm{oracle}}$ that of the best variant per query:

$$\text{oracle gap closed}=\frac{M_{\mathrm{sel}}-M_{\mathrm{orig}}}{M_{\mathrm{oracle}}-M_{\mathrm{orig}}}$$

**Example predictors.** Pre-retrieval maximum IDF, and the normalised query commitment (one common normalisation) over the top $k$ scores $s_i$ with mean $\mu$:

$$\mathrm{IDF}_{\max}(q)=\max_{t\in q}\log\frac{N}{n_t},\qquad \mathrm{NQC}(q)=\frac{1}{\mu}\sqrt{\frac{1}{k}\sum_{i=1}^{k}\left(s_i-\mu\right)^2}$$

**Rank fusion (RQ4).** For variants $v$, with a constant $c$ (commonly 60):

$$\mathrm{RRF}(d)=\sum_{v}\frac{1}{c+\mathrm{rank}_v(d)}$$

**Multiple testing.** With $m$ comparisons and raw p-value $p$ from a paired Wilcoxon test:

$$p_{\mathrm{adj}}=\min(1,\;m\,p)$$

---

## 12. Timeline (about 9 weeks; adjust to the real deadline)

| Week | Work | Status |
|---|---|---|
| 1 | Setup: read the paper and ToT papers, download data, build index, first baseline | Done; BM25 dev baseline confirmed (section 8.4) |
| 2 | BM25 and BM25+RM3 baselines; error analysis | Next |
| 3 | Generate and cache variants (rule-based, then LLM) | Not started |
| 4 | RQ1: oracle analysis | Not started |
| 5 | RQ2: unsupervised QPP selection | Not started |
| 6 | RQ3: supervised selector and ablations | Not started |
| 7 | RQ4: fusion versus selection; other language | Not started |
| 8 | Significance tests, failure analysis | Not started |
| 9 | Report and presentation | Not started |

---

## 13. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Index too big or too slow | Title plus lead section only, or the Korean subset. (Not needed: the full English index built fine.) |
| LLM variants are poor | Rule-based variants alone still answer RQ1 to RQ3. |
| QPP fails to select well | A valid negative result; report it with the oracle-gap analysis. |
| Kaggle GPU quota runs out | Colab T4, or the university 12 GB GPU; a 1.5 to 3 B model on a subset in the worst case. |
| Session drops during a long job | Always use committed runs; checkpoint outputs. |
| Novelty | **Still open:** do a quick literature check that QPP-based variant selection for ToT has not already been published. If something close exists, cite it and position the supervised selector against it. |

---

## 14. Next steps

1. **Preserve the full-run outputs:** download `bm25-dev-metrics.json` and the small per-query results from Kaggle for reproducibility; the large index stays in the private Kaggle dataset.
2. **Literature novelty check** (1 to 2 hours): search for "query performance prediction" together with "tip of the tongue", "query reformulation" or "query variant selection".
3. **Read about 20 dev queries by hand**; record hedging, negations and false details in `docs/error_analysis.md`.
4. **Notebook 2:** attach the index dataset; run BM25 and BM25+RM3 on dev (and on a training subset for the selector); save per-query results.
5. **Rule-based variants** in `src/totqpp/variants/`, then **LLM variants** on Kaggle GPU, cached as JSONL for train and dev.
6. **Retrieve for every variant**, compute the oracle gap (RQ1), then QPP features and selection (RQ2, RQ3).

---

## 15. Key links

- NTCIR ToT guidelines: https://ntcir-tot.github.io/guidelines
- Data on Zenodo: https://zenodo.org/records/18777084
- ToT dataset paper (SIGIR 2026): arXiv 2604.21096; code at https://github.com/kimdanny/ntcir-19-tot
- Base paper: arXiv 2604.22661 (DOI 10.1145/3805712.3808571); code at https://github.com/Narabzad/QPP-4-RAG
- `ir_datasets` fork: https://github.com/NTCIR-ToT/ir_datasets
- NTCIR-19 conference: 8 to 10 December 2026, Tokyo

---

## Appendix A. Glossary

| Term | Meaning |
|---|---|
| ToT | Tip-of-the-tongue: refinding an item you cannot name |
| QPP | Query performance prediction |
| Variant | A rewritten version of the original query |
| Oracle | The best variant per query, chosen with knowledge of the answer |
| RM3 | Pseudo-relevance-feedback query expansion |
| RRF | Reciprocal rank fusion |
| Commit run | Kaggle "Save & Run All": runs on Kaggle's side and survives closing the browser |
| qrels | Relevance judgments: which page is correct for each query |
