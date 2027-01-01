"""Read-only retrieval for a six-document public collection."""
import re
from collections import deque

from threading import Lock
from time import monotonic

import numpy as np

from app.demo.corpus import EXAMPLES, TEXTS, TITLES, vectors
from app.models import AttributedAnswer, SourceAttribution
from app.retrieval.hybrid import retrieve
from app.retrieval.pipeline import generate_answer
from app.services.minilm import load_minilm


class Budget:
    """Rolling per-process limit. One reservation covers generation and review."""
    def __init__(self):
        self.times: deque[float] = deque()
        self.lock = Lock()

    def reserve(self):
        with self.lock:
            now = monotonic()
            while self.times and self.times[0] <= now - 86400:
                self.times.popleft()
            if len(self.times) >= 20 or (self.times and now - self.times[-1] < 30):
                return False
            self.times.append(now)
            return True


BUDGET = Budget()


def terms(text):
    return set(re.findall(r"\w+", text.casefold())) - set(
        "a an the who what when to of in how do does can on and are is i it about for".split()
    )


def row(i, **fields):
    return dict(name=f"taskboard-{i}", chunk=TEXTS[i], sources=[TITLES[i]], offset=0, **fields)


class Snapshot:
    def __init__(self, links):
        self.links = sorted(links)
        self.matrix = vectors()

    def search(self, vector, limit):
        if vector is None:
            return []
        scores = self.matrix[:len(TEXTS)] @ vector
        return [row(int(i), score=float(scores[i])) for i in np.argsort(-scores)[:limit]]

    def fulltext(self, question, limit):
        keywords = terms(question)
        scores = [len(keywords & terms(title + " " + text))
                  for title, text in zip(TITLES, TEXTS, strict=True)]
        return [row(i) for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
                if scores[i]][:limit]

    def expand(self, seeds, limit):
        queue: deque[tuple[int, list[str], int | None]] = deque(
            (int(seed.split("-")[-1]), [], None) for seed in seeds
        )
        seen: set[int] = set()
        related: list[dict] = []
        while queue and len(related) < limit:
            current, path, previous = queue.popleft()
            if len(path) == 2:
                continue
            for a, kind, b in self.links:
                if current not in (a, b):
                    continue
                target = b if current == a else a
                if target == previous or target in seen:
                    continue
                seen.add(target)
                route = path + [f"{TITLES[a]} — {kind} → {TITLES[b]}"]
                related.append(row(target, path=route))
                queue.append((target, route, current))
        return related

    def rank(self, question):
        if question in EXAMPLES:
            vector = self.matrix[len(TEXTS) + list(EXAMPLES).index(question)]
        else:
            try:
                vector = load_minilm().encode([question])[0]
            except Exception:
                vector = None
        hits, trace = retrieve(self, question, vector)
        if vector is None:
            trace.insert(0, "MiniLM unavailable for this query. Using keywords and graph links.")
        return hits, trace


def example_answer(question, hits, trace):
    labels = {hit["name"]: i for i, hit in enumerate(hits, 1)}
    sources, lines = [], []
    for doc, sentence in EXAMPLES[question]:
        key = f"taskboard-{doc}"
        label = labels[key]
        excerpt = re.findall(r"[^.]+\.", TEXTS[doc])[sentence].strip()
        start = TEXTS[doc].index(excerpt)
        hit = hits[label - 1]
        lines.append(f"{excerpt} [{label}]")
        sources.append(SourceAttribution(excerpt, TITLES[doc], excerpt, hit.get("score"),
                                         hit.get("path", []), label, key, start, start + len(excerpt)))
    return AttributedAnswer("\n".join(lines), sources, trace)


def answer(question, links, service=None, model="", budget=BUDGET):
    question = question.strip()
    if not 1 <= len(question) <= 240:
        raise ValueError("Enter a question of 1 to 240 characters.")
    hits, trace = Snapshot(links).rank(question)
    if question in EXAMPLES:
        return "Curated answer · original excerpts", example_answer(question, hits, trace), hits
    status = "Evidence only · generation is off"
    if service and hits:
        if not budget.reserve():
            status = "Evidence only · demo request limit reached"
        else:
            try:
                result = generate_answer(question, service, model, hits, trace)
                if result.sources:
                    return "Groq answer · model-reviewed citations", result, hits
                status = "Evidence only · answer could not be verified"
            except Exception:
                status = "Evidence only · generation unavailable"
    return status, AttributedAnswer("", [], trace), hits
