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
    if not user_query.strip():
        raise ValueError("Enter a question.")
    if hybrid and embeddings is None:
        raise ValueError("Hybrid retrieval requires an embedding provider.")
    if embeddings is not None:
        vector = embeddings.encode([user_query])[0]
        store = PassageStore(graph_store, embeddings.space)
        if hybrid:
            hits, trace = retrieve(store, user_query, vector)
        else:
            hits = store.search(vector)
            trace = [f"Retrieved {len(hits)} passages by cosine similarity"]
        if not hits:
            return AttributedAnswer("No passages found. Index documents in Vector or Hybrid mode.", [], trace)
        return _generate(user_query, llm, model_name, hits, trace)

    trace_steps = [f"🔎 Querying Neo4j Graph Index for: '{user_query}'"]
    initial_matches = graph_store.query_nodes_by_text(user_query)
    if not initial_matches:
        return AttributedAnswer(
            content="No matching nodes found in the knowledge graph to answer your query.",
            sources=[], execution_steps=trace_steps,
        )

    trace_steps.append(f"📊 Identified {len(initial_matches)} potential starting points")
    contexts = {row["entity_key"]: row for row in initial_matches[:3]}
    for match in initial_matches[:3]:
        trace_steps.append(f"🔗 Traversing paths from node: {match['name']}")
        for nb in graph_store.fetch_hops_context(match["entity_key"], depth=2):
            contexts.setdefault(nb["entity_key"], nb)
            trace_steps.append(f"  → Found connected element: {nb['name']}")

    passages = graph_store.fetch_passages(list(contexts))
    if not passages:
        return AttributedAnswer("No original passages found. Re-index the source documents.", [], trace_steps)
    return _generate(user_query, llm, model_name, passages, trace_steps)


def _generate(user_query, llm, model_name, combined_contexts, trace_steps):
    compiled_context, provenance_reference = build_context(combined_contexts)
    if not provenance_reference:
        return AttributedAnswer("No evidence fits the context budget.", [], trace_steps)
    for label, row in provenance_reference.items():
        if "rrf" in row:
            trace_steps.append(f"{label} {row['sources'][0]} | RRF {row['rrf']:.5f} | ranks {row['ranks']}")
    trace_steps.append(f"Compiled {len(provenance_reference)} references, {len(compiled_context.encode())} bytes")

    return grounded_answer(user_query, compiled_context, provenance_reference, llm, model_name, trace_steps)
