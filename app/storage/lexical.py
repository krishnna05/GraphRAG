"""Shared query construction for Neo4j full-text indexes."""
import re


def lucene_terms(question: str) -> str:
    """Quote individual terms so input cannot supply Lucene operators."""
    terms = list(dict.fromkeys(re.findall(r"\w+", question.casefold())))[:32]
    return " OR ".join(f'"{term[:100]}"' for term in terms)
