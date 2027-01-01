"""Optional Aura graph. Only the explicit CLI seed operation writes to Neo4j."""
from neo4j import GraphDatabase, READ_ACCESS, Query

from app.demo.corpus import LINKS, TITLES, VERSION


def read_links(driver):
    with driver.session(default_access_mode=READ_ACCESS) as session:
        rows = session.run(Query("""
            MATCH (a:TaskBoardDemo {version:$version})-[r:DEMO_LINK]->(b:TaskBoardDemo {version:$version})
            RETURN a.idx AS src, r.kind AS kind, b.idx AS dst LIMIT 32
        """, timeout=3), version=VERSION)
        links = [(r["src"], r["kind"], r["dst"]) for r in rows]
    if sorted(links) != sorted(LINKS):
        raise ValueError("Incomplete demo graph")
    return links


def connect(uri, user, password):
    return GraphDatabase.driver(uri, auth=(user, password), connection_timeout=3,
                                connection_acquisition_timeout=5, max_transaction_retry_time=0)


def seed(driver):
    with driver.session() as session:
        session.run("""
            UNWIND $edges AS edge
            MERGE (a:TaskBoardDemo {version:$version, idx:edge.src})
            MERGE (b:TaskBoardDemo {version:$version, idx:edge.dst})
            SET a.title = $titles[edge.src], b.title = $titles[edge.dst]
            MERGE (a)-[:DEMO_LINK {kind:edge.kind}]->(b)
        """, version=VERSION, titles=TITLES,
            edges=[dict(src=a, kind=k, dst=b) for a, k, b in LINKS]).consume()
    read_links(driver)


if __name__ == "__main__":
    from app.config import load_settings

    config = load_settings()

    with connect(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD) as database:
        seed(database)
