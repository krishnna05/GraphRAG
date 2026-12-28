"""Compare like-for-like runs. Exit nonzero on ranking regressions.

Example: python -m evaluation.compare evaluation/results/test.json candidate.json
"""
import argparse
import json
from pathlib import Path

from evaluation.metrics import summarize


def compare(baseline, candidate):
    for field in ("dataset_sha256", "split", "cutoff"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"Incompatible {field}")
    changes = {}
    for mode, before in baseline["results"].items():
        after = candidate["results"][mode]
        if [(r["question"], r["gold"]) for r in before] != [(r["question"], r["gold"]) for r in after]:
            raise ValueError(f"Different question labels for {mode}")
        old = summarize(before, baseline["cutoff"])
        new = summarize(after, candidate["cutoff"])
        changes[mode] = {
            metric: round(new[metric] - old[metric], 5)
            for metric in ("recall", "precision", "ndcg", "mrr", "all_evidence", "p95_ms")
        }
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    changes = compare(*(json.loads(path.read_text(encoding="utf8")) for path in (args.baseline, args.candidate)))
    print(json.dumps(changes, indent=2))
    # Local timing depends on hardware and load. Only gate deterministic ranking metrics.
    if any(delta < 0 for row in changes.values() for key, delta in row.items() if key != "p95_ms"):
        raise SystemExit(1)
