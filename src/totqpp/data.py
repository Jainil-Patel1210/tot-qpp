"""Loading NTCIR-19 ToT queries, qrels and TREC run files."""
import json
from collections import defaultdict


def load_queries(path):
    """JSONL with fields query_id, query -> {qid: query_text}."""
    with open(path, encoding="utf-8") as f:
        return {str(j["query_id"]): j["query"] for j in map(json.loads, f)}


def load_qrels(path):
    """TREC qrels (qid 0 docid rel) -> {qid: relevant_docid}. ToT has one relevant doc per query."""
    qrels = {}
    with open(path) as f:
        for line in f:
            qid, _, did, rel = line.split()
            if int(rel) > 0:
                qrels[qid] = did
    return qrels


def load_run(path):
    """TREC run file -> {qid: [docid, ...]} sorted by rank."""
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, did, rank, _score, _tag = line.split()
            run[qid].append((int(rank), did))
    return {q: [d for _, d in sorted(v)] for q, v in run.items()}


def write_run(results, path, run_id):
    """results: {qid: list of hits with .docid/.score, or list of (docid, score)}."""
    with open(path, "w") as f:
        for qid, hits in results.items():
            for i, h in enumerate(hits, 1):
                docid, score = (h.docid, h.score) if hasattr(h, "docid") else h
                f.write(f"{qid} Q0 {docid} {i} {score:.4f} {run_id}\n")
