"""Public portfolio demo, isolated from the administrative UI."""
import streamlit as st

from frontend.settings import ui_settings
from app.demo.aura import connect, read_links
from app.demo.corpus import EXAMPLES, LINKS
from app.demo.runtime import answer
from app.services.groq_provider import GroqService


@st.cache_data(ttl=300, show_spinner=False)
def graph(uri, user, _password):
    if _password and uri.startswith("neo4j+s://"):
        try:
            with connect(uri, user, _password) as driver:
                return "Neo4j Aura", read_links(driver)
        except Exception:
            return "Bundled graph · Aura unavailable", LINKS
    return "Bundled graph", LINKS


def main():
    st.set_page_config(page_title="GraphRAG · TaskBoard", page_icon="🔎", layout="centered")
    st.caption("GRAPHRAG    /    READ-ONLY DEMO    /    KRISHNA VISHWAKARMA")
    st.title("Ask TaskBoard")
    st.write("Explore six fictional product documents. Follow each answer back to the exact source text.")
    config = ui_settings()
    service = GroqService(config.GROQ_API_KEY) if config.GROQ_API_KEY else None
    questions = list(EXAMPLES)
    choice = st.radio("Choose a question", questions + ["Ask your own question"])
    custom = choice not in EXAMPLES
    if custom:
        st.caption("Custom questions use MiniLM on the server. " + (
            "Groq receives the question and public excerpts. Avoid personal data." if service
            else "Generation is off. Search returns ranked excerpts only."
        ))
        with st.form("search"):
            question = st.text_input("Your question", max_chars=240)
            submitted = st.form_submit_button("Search documents", type="primary")
        if not submitted or not question.strip():
            return
    else:
        question = choice

    with st.spinner("Finding evidence…"):
        backend, links = graph(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
        status, result, hits = answer(question, links, service, config.DEMO_MODEL)
    st.divider()
    st.caption(status)
    if result.content:
        st.write(result.content)
    elif hits:
        st.write("Review the closest passages below. Relevance does not establish an answer.")
    else:
        st.info("No matching passages found. Try a TaskBoard example.")
    st.subheader("Source passages")
    cited = {item.citation_id for item in result.sources}
    for i, hit in enumerate(hits, 1):
        with st.expander(f"[{i}] {hit['sources'][0]}", expanded=i in cited or (not cited and i == 1)):
            st.text(hit["chunk"])
            for source in result.sources:
                if source.citation_id == i:
                    st.caption(f"Characters {source.start}–{source.end} · end exclusive")
                    st.text(source.reference_text)
            for step in hit.get("path", []):
                st.caption(step)
            st.caption(f"RRF {hit['rrf']:.4f} · channel ranks " +
                       ", ".join(f"{key} #{rank}" for key, rank in hit["ranks"].items()))
    with st.expander("How retrieval worked"):
        st.write(f"{backend} · local ranking · reciprocal rank fusion (k = 60)")
        st.write("Examples use precomputed MiniLM vectors and curated excerpts. "
                 "Custom questions use live retrieval. Model checks can make mistakes.")
        for step in result.execution_steps:
            st.text(step)
    st.link_button("View source on GitHub", "https://github.com/krishnna05/GraphRAG")
