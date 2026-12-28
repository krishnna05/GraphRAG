"""Binary relevance at a fixed cutoff, macro averaged over answerable questions."""
from math import ceil, log2
from statistics import mean


def score(ranked, relevant, k=5):
    if k < 1 or not relevant:
        raise ValueError("Require positive k and nonempty relevance labels.")
    gold = set(relevant)
    seen, ranks = set(), []
    for i, key in enumerate(ranked[:k], 1):
        if key in gold and key not in seen:
            ranks.append(i)
        seen.add(key)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return {
        "recall": len(ranks) / len(gold),
        "precision": len(ranks) / k,
        "mrr": 1 / ranks[0] if ranks else 0,
        "ndcg": sum(1 / log2(i + 1) for i in ranks) / ideal,
        "all_evidence": int(len(ranks) == len(gold)),
    }


def summarize(rows, k=5):
    scores = [score(r["ranked"], r["gold"], k) for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    times = sorted(t for r in rows for t in r["ms"])
    return {
        "answerable": len(scores),
        "negative": len(negative),
        "negative_with_hits": sum(bool(r["ranked"]) for r in negative),
        "p50_ms": round(times[ceil(len(times) * .5) - 1], 3),
        "p95_ms": round(times[ceil(len(times) * .95) - 1], 3),
        **({key: round(mean(s[key] for s in scores), 5) for key in scores[0]} if scores else {}),
    }
