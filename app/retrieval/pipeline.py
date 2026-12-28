from app.services.citations import grounded_answer
from app.retrieval.context import build_context
from app.retrieval.hybrid import retrieve
from app.services.embeddings import Embeddings
from app.storage.passages import PassageStore
from app.storage.neo4j_store import Neo4jGraphStore
from app.services.llm import LanguageService
from app.models import AttributedAnswer


def run_attributed_graph_rag(
    user_query: str, graph_store: Neo4jGraphStore, llm: LanguageService,
    model_name: str = "llama3.2", *, embeddings: Embeddings | None = None, hybrid: bool = False,
) -> AttributedAnswer:
    if hybrid and embeddings is None:
        raise ValueError("Hybrid retrieval requires an embedding provider.")
    mode = "hybrid" if hybrid else "vector" if embeddings is not None else "graph"
    store = PassageStore(graph_store, embeddings.space) if embeddings is not None else None
    hits, trace = retrieve_passages(user_query, graph_store, mode, store, embeddings)
    if not hits:
        return AttributedAnswer("No matching passages found. Check that documents are indexed.", [], trace)
    return generate_answer(user_query, llm, model_name, hits, trace)


def retrieve_passages(
    user_query: str, graph_store: Neo4jGraphStore, mode: str,
    store: PassageStore | None = None, embeddings: Embeddings | None = None,
) -> tuple[list[dict], list[str]]:
    """Shared retrieval boundary for interactive queries and offline evaluation."""
    if not user_query.strip():
        raise ValueError("Enter a question.")
    if mode != "graph":
        if store is None or mode not in {"vector", "hybrid", "fulltext"}:
            raise ValueError("Expected a passage store and a supported retrieval mode.")
        if mode == "fulltext":
            return store.fulltext(user_query), ["Full-text retrieval"]
        if embeddings is None:
            raise ValueError("Vector retrieval requires an embedding provider.")
        vector = embeddings.encode([user_query])[0]
        if mode == "hybrid":
            return retrieve(store, user_query, vector)
        hits = store.search(vector)
        return hits, [f"Retrieved {len(hits)} passages by cosine similarity"]

    trace_steps = ["Searching graph entities"]
    initial_matches = graph_store.query_nodes_by_text(user_query)
    if not initial_matches:
        return [], trace_steps
    trace_steps.append(f"Matched {len(initial_matches)} starting points")
    contexts = {row["entity_key"]: row for row in initial_matches[:3]}
    for match in initial_matches[:3]:
        trace_steps.append(f"🔗 Traversing paths from node: {match['name']}")
        for nb in graph_store.fetch_hops_context(match["entity_key"], depth=2):
            contexts.setdefault(nb["entity_key"], nb)
            trace_steps.append(f"  → Found connected element: {nb['name']}")

    passages = graph_store.fetch_passages(list(contexts))
    return passages, trace_steps


def generate_answer(user_query, llm, model_name, combined_contexts, trace_steps):
    compiled_context, provenance_reference = build_context(combined_contexts)
    if not provenance_reference:
        return AttributedAnswer("No evidence fits the context budget.", [], trace_steps)
    for label, row in provenance_reference.items():
        if "rrf" in row:
            trace_steps.append(f"{label} {row['sources'][0]} | RRF {row['rrf']:.5f} | ranks {row['ranks']}")
    trace_steps.append(f"Compiled {len(provenance_reference)} references, {len(compiled_context.encode())} bytes")

    return grounded_answer(user_query, compiled_context, provenance_reference, llm, model_name, trace_steps)
