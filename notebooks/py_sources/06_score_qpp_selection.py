"""Exploratory score-only QPP selection on the four rule-based dev runs.

Run locally from the project root: python notebooks/py_sources/06_score_qpp_selection.py
No model fitting or tuning is performed. Do not select a winning predictor on
dev and report it as a held-out result; all predictors are shown separately.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from totqpp.qpp.score import score_features

FOLDER = ROOT / "results" / "variants"
ORDER = ["original", "clean", "keywords", "salient_sentences"]
rows = {row["qid"]: row for row in map(json.loads,
        (FOLDER / "rule-variant-dev-perquery.jsonl").read_text().splitlines())}
assert len(rows) == 500


def load_scores(kind):
    scores = defaultdict(list)
    with (FOLDER / f"{kind}-dev.run").open() as f:
        for line in f:
            qid, _, _docid, rank, score, _tag = line.split()
            if int(rank) <= 100:
                scores[qid].append((int(rank), float(score)))
    assert set(scores) == set(rows), (kind, len(scores))
    return {qid: [score for _, score in sorted(items)]
            for qid, items in scores.items()}


features = {kind: {qid: score_features(scores) for qid, scores in load_scores(kind).items()}
            for kind in ORDER}
methods = list(next(iter(next(iter(features.values())).values())).keys())
metrics = ["DCG", "RR", "S@1", "S@10", "S@100", "S@1000"]
original_dcg = sum(row["variants"]["original"]["DCG"] for row in rows.values()) / 500
oracle_dcg = sum(row["variants"][row["oracle_variant"]]["DCG"] for row in rows.values()) / 500
results = {}
selections = []

for method in methods:
    # A score tie favors the original. The order is fixed independently of labels.
    tie_order = ORDER
    chosen = {qid: max(tie_order, key=lambda kind: features[kind][qid][method]) for qid in rows}
    values = {metric: sum(rows[qid]["variants"][chosen[qid]][metric] for qid in rows) / 500
              for metric in metrics}
    results[method] = {
        **values,
        "gap_closed_vs_original": ((values["DCG"] - original_dcg) / (oracle_dcg - original_dcg)),
        "chosen_types": dict(Counter(chosen.values())),
    }
    for qid, kind in chosen.items():
        selections.append({"qid": qid, "method": method, "variant": kind,
                           "prediction": features[kind][qid][method],
                           "DCG": rows[qid]["variants"][kind]["DCG"]})

summary = {
    "candidates": ORDER,
    "tie_order": tie_order,
    "fixed_keywords_DCG": sum(row["variants"]["keywords"]["DCG"] for row in rows.values()) / 500,
    "original_DCG": original_dcg,
    "oracle_DCG": oracle_dcg,
    "methods": results,
}
(FOLDER / "score-qpp-dev-metrics.json").write_text(json.dumps(summary, indent=2))
with (FOLDER / "score-qpp-dev-selections.jsonl").open("w") as f:
    for row in selections:
        f.write(json.dumps(row) + "\n")
print(json.dumps(summary, indent=2))
