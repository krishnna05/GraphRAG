"""Run with python -m evaluation.benchmark --split dev|test. Requires Docker."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import secrets
import subprocess
from time import monotonic, perf_counter, sleep

from app.models import GraphEdge, GraphNode, normalize_entity_name
from app.retrieval.pipeline import retrieve_passages
from app.services.minilm import REVISION, load_minilm
from app.storage.neo4j_store import Neo4jGraphStore
from app.storage.passages import PassageStore
from evaluation.dataset import CHAINS, cases
from evaluation.metrics import summarize

IMAGE = "neo4j:2026.08.1-community"
MODES = ("graph", "fulltext", "vector", "hybrid")
ROOT = Path(__file__).resolve().parent


@contextmanager
def isolated_graph():
    """Never accept deployment credentials or write into a pre-existing database."""
    password = secrets.token_hex(20)
    container = subprocess.check_output(
        ["docker", "run", "--rm", "-d", "-p", "127.0.0.1::7687", "-e", "NEO4J_AUTH", IMAGE],
        env={**os.environ, "NEO4J_AUTH": f"neo4j/{password}"}, text=True,
    ).strip()
    try:
        address = subprocess.check_output(["docker", "port", container, "7687/tcp"], text=True).strip()
        deadline = monotonic() + 120
        while monotonic() < deadline:
            logs = subprocess.check_output(["docker", "logs", container], stderr=subprocess.STDOUT)
            if b"Started." in logs:
                break
            sleep(1)
        else:
            raise TimeoutError("Disposable Neo4j failed to start.")
        graph = Neo4jGraphStore("bolt://" + address, "neo4j", password)
        try:
            yield graph
        finally:
            graph.shutdown()
    finally:
        subprocess.run(["docker", "stop", container], check=True, stdout=subprocess.DEVNULL)


def populate(store, encoder):
    # Fixed annotations isolate retrieval from LLM extraction variance.
    passages = []
    for topic, rows in CHAINS.items():
        for i, (left, kind, right, fact, *_) in enumerate(rows, 1):
            doc = f"{topic}-{i}"
            chunk, = encoder.split(doc, fact)
            a, b = map(normalize_entity_name, (left, right))
            nodes = [GraphNode(key, name, "ENTITY", fact, doc, fact)
                     for key, name in [(a, left), (b, right)]]
            edge = GraphEdge(a, b, left, right, kind, fact, doc)
            passages.append((chunk, nodes, [edge]))
    vectors = encoder.encode([chunk.text for chunk, _, _ in passages])
    store.save([(chunk, vector, nodes, edges)
                for (chunk, nodes, edges), vector in zip(passages, vectors, strict=True)])
    return {chunk.chunk_id: chunk.document_name for chunk, _, _ in passages}


def run(graph, split, repeats):
    encoder = load_minilm()
    store = PassageStore(graph, encoder.space)
    docs = populate(store, encoder)
    queries = [case for case in cases() if case.split == split]
    data: dict[str, list[dict]] = {mode: [] for mode in MODES}
    for mode in MODES:
        retrieve_passages("Amber queue", graph, mode, store, encoder)
    rng = random.Random(42)
    for case in queries:
        samples: dict[str, list[tuple[list[str], float]]] = {mode: [] for mode in MODES}
        for _ in range(repeats):
            for mode in rng.sample(MODES, len(MODES)):
                start = perf_counter()
                hits, _ = retrieve_passages(case.question, graph, mode, store, encoder)
                ms = (perf_counter() - start) * 1000
                ranked = [docs[hit["name"]] for hit in hits[:5]]
                samples[mode].append((ranked, round(ms, 3)))
        for mode, runs in samples.items():
            data[mode].append(dict(question=case.question, category=case.category, gold=case.relevant,
                                   ranked=runs[0][0], ms=[t for _, t in runs],
                                   stable=all(ids == runs[0][0] for ids, _ in runs)))
    report = {
        "split": split, "cutoff": 5, "documents": len(docs), "questions": len(queries),
        "repeats": repeats, "neo4j": IMAGE, "model": encoder.space.model, "revision": REVISION,
        "python": platform.python_version(), "os": platform.system(), "cpu": platform.processor(),
        "onnxruntime": version("onnxruntime"), "threads": 2,
        "dataset_sha256": sha256(json.dumps([CHAINS, [asdict(c) for c in cases()]]).encode()).hexdigest(),
        "summary": {mode: summarize(rows) for mode, rows in data.items()},
        "categories": {mode: {
            category: summarize([r for r in rows if r["category"] == category])
            for category in sorted({r["category"] for r in rows})
        } for mode, rows in data.items()},
        "results": data,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Candidate report path. Defaults to an ignored local file.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with isolated_graph() as graph:
        report = run(graph, args.split, args.repeats)
    output = args.output or ROOT / "results" / f"{args.split}.candidate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(output)
    print(json.dumps(report["summary"], indent=2))
