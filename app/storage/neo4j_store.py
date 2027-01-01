from typing import Dict, List

from neo4j import GraphDatabase

from app.models import GraphEdge, GraphNode
from app.storage.lexical import lucene_terms


class Neo4jGraphStore:
    """Encapsulates Neo4j schema, writes, retrieval and graph traversal."""

    def __init__(self, connection_url: str, auth_user: str, auth_pass: str):
        self.db_driver = GraphDatabase.driver(
            connection_url, auth=(auth_user, auth_pass), max_connection_pool_size=16,
            connection_timeout=5, connection_acquisition_timeout=10, max_transaction_retry_time=10,
        )
        try:
            self.ensure_schema()
        except Exception:
            self.shutdown()
            raise

    def shutdown(self) -> None:
        self.db_driver.close()

    def ensure_schema(self) -> None:
        with self.db_driver.session() as session:
            session.run(
                """
                CREATE CONSTRAINT graph_node_entity_key IF NOT EXISTS
                FOR (n:GraphNode) REQUIRE n.entity_key IS UNIQUE
                """
            )
            session.run(
                """
                CREATE INDEX graph_node_name IF NOT EXISTS
                FOR (n:GraphNode) ON (n.name)
                """
            )

            session.run(
                "CREATE FULLTEXT INDEX graph_entity_names IF NOT EXISTS "
                "FOR (n:GraphNode) ON EACH [n.name]"
            ).consume()
            session.run("CALL db.awaitIndex('graph_entity_names', 60)").consume()

    def reset_database(self) -> None:
        with self.db_driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def insert_nodes(self, nodes: List[GraphNode]) -> None:
        if not nodes:
            return
        with self.db_driver.session() as session:
            session.execute_write(self._insert_nodes_tx, nodes)

    @staticmethod
    def _insert_nodes_tx(tx, nodes: List[GraphNode]) -> None:
        tx.run(
            """
            UNWIND $nodes AS node
            MERGE (e:GraphNode {entity_key: node.entity_key})
            SET e.name = CASE WHEN e.name IS NULL OR e.name = '' THEN node.display_name ELSE e.name END,
                e.category = CASE WHEN e.category IS NULL OR e.category = '' THEN node.category ELSE e.category END,
                e.summary = CASE WHEN e.summary IS NULL OR e.summary = '' THEN node.summary ELSE e.summary END,
                e.origin_documents = CASE
                    WHEN e.origin_documents IS NULL THEN [node.origin_document]
                    WHEN node.origin_document IN e.origin_documents THEN e.origin_documents
                    ELSE e.origin_documents + node.origin_document
                END,
                e.text_snippet = CASE WHEN e.text_snippet IS NULL OR e.text_snippet = '' THEN node.text_snippet ELSE e.text_snippet END
            """,
            nodes=[node.__dict__ for node in nodes],
        )

    def insert_edges(self, edges: List[GraphEdge]) -> None:
        if not edges:
            return
        with self.db_driver.session() as session:
            session.execute_write(self._insert_edges_tx, edges)

    @staticmethod
    def _insert_edges_tx(tx, edges: List[GraphEdge]) -> None:
        tx.run(
            """
            UNWIND $edges AS edge
            MATCH (x:GraphNode {entity_key: edge.source_entity_key})
            MATCH (y:GraphNode {entity_key: edge.target_entity_key})
            MERGE (x)-[r:LINKED_TO {type: edge.edge_type, origin_document: edge.origin_document}]->(y)
            SET r.context = edge.context
            """,
            edges=[edge.__dict__ for edge in edges],
        )

    def query_nodes_by_text(self, text_query: str) -> List[Dict]:
        terms = lucene_terms(text_query)
        if not terms:
            return []
        with self.db_driver.session() as session:
            return session.run("""
                CALL db.index.fulltext.queryNodes('graph_entity_names', $terms)
                YIELD node AS n, score
                RETURN n.entity_key AS entity_key, n.name AS name, score
                ORDER BY score DESC, entity_key LIMIT 12
            """, terms=terms).data()

    def fetch_hops_context(self, start_entity_key: str, depth: int = 2) -> List[Dict]:
        depth = max(1, min(depth, 4))
        query = f"""
            MATCH path = (root:GraphNode {{entity_key: $entity_key}})-[:LINKED_TO*1..{depth}]-(neighbor:GraphNode)
            RETURN DISTINCT neighbor.entity_key AS entity_key,
                   neighbor.name AS name,
                   neighbor.summary AS summary,
                   neighbor.origin_documents AS sources,
                   neighbor.text_snippet AS chunk,
                   [rel IN relationships(path) | rel.context] AS path_contexts
            ORDER BY size(path_contexts), entity_key, path_contexts LIMIT 25
        """
        with self.db_driver.session() as session:
            cursor = session.run(query, entity_key=start_entity_key)
            return [dict(record) for record in cursor]

    def get_stats(self) -> Dict[str, int]:
        with self.db_driver.session() as session:
            nodes = session.run("MATCH (n:GraphNode) RETURN count(n) AS cnt").single(strict=True)["cnt"]
            edges = session.run("MATCH ()-[r:LINKED_TO]->() RETURN count(r) AS cnt").single(strict=True)["cnt"]
            return {"nodes": nodes, "edges": edges}

    def fetch_passages(self, entity_keys: list[str]) -> list[dict]:
        """Resolve graph matches to original documents, prioritizing seed entities."""
        with self.db_driver.session() as session:
            return session.run("""
                UNWIND range(0, size($keys)-1) AS priority
                MATCH (n:GraphNode {entity_key: $keys[priority]})<-[:MENTIONS]-(c:Chunk)
                      <-[:HAS_CHUNK]-(d:Document)
                WITH c, d, min(priority) AS best
                RETURN c.chunk_id AS name, c.text AS chunk, c.start_offset AS offset,
                       [d.name] AS sources, [$keys[best]] AS path
                ORDER BY best, offset, name LIMIT 24
            """, keys=entity_keys).data()
