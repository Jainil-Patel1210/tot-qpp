"""BM25 / RM3 retrieval with Pyserini. Requires Java 21 with JAVA_HOME set before import.

Call set_java_heap() before the first Pyserini import: the JVM heap cannot change once it starts.
"""


def set_java_heap(xmx="20g"):
    import jnius_config
    if not jnius_config.vm_running:
        jnius_config.add_options(f"-Xmx{xmx}")


def get_searcher(index_dir, k1=0.9, b=0.4, rm3=False, fb_terms=10, fb_docs=10, orig_weight=0.5):
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(index_dir)
    s.set_bm25(k1, b)
    if rm3:
        s.set_rm3(fb_terms, fb_docs, orig_weight)
    return s


def search_all(searcher, queries, k=1000, threads=4, batch=16, max_terms_fallback=300):
    """queries: {qid: text} -> {qid: [(docid, score), ...]}.

    Searches in small batches and keeps only (docid, score): each Pyserini hit also loads the
    full stored document, so holding hundreds of thousands of hits exhausts Java memory.
    """
    items = list(queries.items())
    res = {}
    for i in range(0, len(items), batch):
        chunk = dict(items[i:i + batch])
        try:
            hits = searcher.batch_search(list(chunk.values()), list(chunk), k=k, threads=threads)
        except Exception as e:
            print("batch failed, per-query fallback:", e)
            hits = {}
            for qid, t in chunk.items():
                try:
                    hits[qid] = searcher.search(t, k=k)
                except Exception:
                    hits[qid] = searcher.search(" ".join(t.split()[:max_terms_fallback]), k=k)
        for qid, hs in hits.items():
            res[qid] = [(h.docid, h.score) for h in hs]
    return res


def docids(results):
    """{qid: [(docid, score)]} -> {qid: [docid]} for evaluate.evaluate()."""
    return {q: [d for d, _ in v] for q, v in results.items()}
