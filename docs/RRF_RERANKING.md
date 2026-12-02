# RRF semantic reranking — Notebook 21

Prepared 2 December 2026. RRF is the strongest measured deployable system on batch 01 (DCG 0.263830, Success@10 0.292). The next hypothesis is that a query/document cross-encoder can improve the order of its top 100 candidates. This is a new exploratory extension on a batch already examined; reserve unused train qids 1001–1500 for confirmation of any chosen recipe.

## Version 1 import failure and fix

The first run failed after 140 seconds in code cell 2, before model scoring. `from pyserini.search.lucene import LuceneSearcher` imported optional encoder code, which initialized an OpenAI client and raised a missing-credentials exception. This notebook uses no OpenAI embeddings or API calls. The log is preserved in `results/failures/notebook21-v1-log.txt`. PyTorch had already detected Tesla T4; the TensorFlow CUDA warning and pip conflict messages were not the terminating exception.

The updated notebook imports `LuceneIndexReader` directly from `pyserini.index.lucene` and calls its stored-document API. It verifies the document count and a nonempty raw page before loading the reranker. This uses the documented [index-reader interface](https://github.com/castorini/pyserini/blob/master/pyserini/index/lucene/_base.py) and avoids importing the search/encoder package. No API key or dummy credentials are required. Model, ranking, input, truncation and evaluation config are unchanged.

Re-import the updated local Notebook 21 with the same two inputs and GPU/Internet settings, then Save & Run All. This failed version produced only the config file, so there are no completed reranking rows to resume. Local source/cell compilation and a guarded dependency-cell interface test passed while search, encoder and OpenAI imports were explicitly blocked. Full Kaggle dependency loading and GPU inference still require the rerun.

## Version 2 index-format failure and pinned fix

The second run failed after 124.8 seconds when opening the index, before model loading/scoring. Its reader rejected `_7_Lucene90_0.dvm` format version 2, accepting only version 0. The OpenAI-import problem was no longer present. The notebook's old `transformers<5` constraint allowed pip to choose a Pyserini release with an older Lucene reader; recent Pyserini releases require Transformers 5. The setup should have pinned the compatible stack instead of leaving Pyserini unpinned.

The corrected install is **`pyserini==2.5.0` with `transformers==5.25.0`**. Verified the [official Pyserini 2.5.0 artifact](https://pypi.org/project/pyserini/2.5.0/) against PyPI's SHA-256, inspected its bundled Anserini 2.4.0 POM (Lucene 10.5.0, Java 21), and inspected the exact codec class: `Lucene90DocValuesFormat` supports versions 0 through 2. Compatibility evidence is saved in `results/failures/notebook21-compatibility-check.json`; the original log is `results/failures/notebook21-v2-log.txt`.

The notebook now uses the pinned bundled jar directory explicitly, requires a fresh JVM, prints package/Lucene versions before index opening, checks Lucene >=10.4, and records Lucene version in its output. It retains direct stored-page access and uses Transformers 5's `dtype=torch.float32` argument. Experiment config, model revision, rankings and token budget are unchanged. No index rebuild is indicated by the observed version mismatch. Exact opening of the private index and GPU inference still require Kaggle; artifact/codec compatibility was verified locally, not the complete runtime.

Import the latest local Notebook 21 and use a **fresh Save & Run All** version with the same two inputs, GPU T4 and Internet. Do not reuse an interactive session whose JVM has already loaded the old jar. Expected startup: `Pinned packages: Pyserini 2.5.0 Transformers 5.25.0`, followed by `Loaded Lucene: 10.5.0`. Neither failed run has completed scoring rows to resume.

## Execute on Kaggle GPU

1. Import `notebooks/21_rrf_cross_encoder.ipynb` and name it `tot-21-rrf-cross-encoder`.
2. Attach exactly two inputs: the private Dataset `jainilpatel12/tot-en-bm25-index` and the completed output of `tot-17-heldout-targeted-retrieval`. That output must include the ranked lists, evaluation texts and retrieval manifest.
3. Select GPU T4 (T4 x2 is fine; the notebook uses GPU 0), enable Internet, then Save Version → Save & Run All.
4. The first cell should report 500 queries, 100 pages per query and 50,000 pairs. It reconstructs the same fixed RRF lists, opens the stored documents, and runs the small cross-encoder. It does not repeat BM25 retrieval or train a model.
5. Progress appears after the first query and then every ten queries. Each query is flushed/synced to `rrf-reranker-checkpoint.jsonl`. If interrupted, attach the previous version's output to the unchanged notebook to recover completed queries.
6. Send the entire output ZIP and executed notebook. Required outputs: `rrf-reranker-config.json`, `rrf-reranker-checkpoint.jsonl`, `rrf-reranker-rankings.jsonl`, `rrf-reranker-perquery.jsonl`, and `rrf-reranker-metrics.json`.

## Fixed recipe and limits

- Model: [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` from the publisher's [metadata](https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2). It is trained on MS MARCO passage ranking; transfer to ToT is an experiment, not an assumed improvement.
- Input query: unchanged concise Qwen3B description. Input page: stored `contents`, which begins with the title and continues with body text. Model limit is 512 tokens per query/page pair, with document-only truncation. The run counts truncated pairs; facts later in a long page may be invisible to this baseline. No selective rewrite or label-guided passage extraction is used.
- Precision: float32; inference batch 32. Rank by raw model logit, with the original RRF position breaking ties.
- Rerank only the top 100. Append RRF positions 101–1000 unchanged. This preserves the top-100 and top-1,000 candidate sets exactly, so Success@100 and Success@1000 must stay at 0.500 and 0.684. It can change DCG, RR, Success@1 and Success@10. It cannot recover a missing candidate.
- Read qrels for evaluation only after all reranker scores are checkpointed. No fine-tuning or parameter selection is performed within the run. Compare against fixed RRF using paired query bootstrap intervals and win/loss/tie counts.

If the reranker helps, freeze this recipe and test it against RRF on unused qids 1001–1500 before a generalization claim. If it hurts, preserve the negative result and use its page/query evidence to decide whether long-document handling or model transfer deserves another controlled experiment. The completed frozen-selector results remain a separate checkpoint.

Local verification: source/cell compilation, exact reconstruction of all 500 saved RRF lists, complete checkpoint recovery including a truncated trailing line, and evaluation against synthetic identity scores reproducing the actual RRF metrics. Real stored-page loading and GPU inference await Kaggle. No runtime or retrieval-quality improvement is claimed yet.
