"""Combine independent chunk rankings without comparing their raw scores."""
from collections import defaultdict
from math import fsum


def fuse(**rankings: list[dict]) -> list[dict]:
    rows: dict[str, dict] = {}
    ranks: defaultdict[str, dict[str, int]] = defaultdict(dict)
    for channel, hits in rankings.items():
        seen = set()
        for hit in hits:
            key = hit["name"]
            if key in seen:
                continue
            seen.add(key)
            ranks[key][channel] = len(seen)
            rows.setdefault(key, {}).update(hit)
    for key, row in rows.items():
        row["ranks"] = ranks[key]
        row["rrf"] = fsum(1 / (60 + rank) for rank in ranks[key].values())
    # Equal rank sums are common on small corpora. Prefer the closer semantic match.
    return sorted(rows.values(), key=lambda row: (
        -row["rrf"], row["ranks"].get("vector", float("inf")), row["name"]
    ))


def retrieve(store, question: str, vector: list[float]) -> tuple[list[dict], list[str]]:
    semantic = store.search(vector, limit=20)
    lexical = store.fulltext(question, limit=20)
    initial = fuse(vector=semantic, text=lexical)
    seeds = [row["name"] for row in initial[:3]]
    related = store.expand(seeds, limit=20) if seeds else []
    ranked = fuse(vector=semantic, text=lexical, graph=related)
    trace = [
        f"Vector {len(semantic)}, full-text {len(lexical)}, graph {len(related)}",
        f"Reciprocal rank fusion (k=60) returned {len(ranked)} unique passages",
    ]
    return ranked, trace
