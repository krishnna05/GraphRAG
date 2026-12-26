"""Neo4j storage for passages and their extracted graph."""
from dataclasses import asdict

from app.services.embeddings import DIMENSIONS, MODEL
from app.storage.neo4j_store import Neo4jGraphStore


class PassageStore:
    def __init__(self, graph: Neo4jGraphStore):
        self.driver = graph.db_driver
        with self.driver.session() as session:
            for statement in (
                "CREATE CONSTRAINT passage_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
                "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
                f"""CREATE VECTOR INDEX chunk_embeddinggemma IF NOT EXISTS
                    FOR (c:Chunk) ON c.embedding OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",
            ):
                session.run(statement).consume()
            session.run("CALL db.awaitIndex('chunk_embeddinggemma', 60)").consume()

    def save(self, passages):
        with self.driver.session() as session:
            session.execute_write(self._write, passages)

    @staticmethod
    def _write(tx, passages):
        nodes = [node for _, _, entities, _ in passages for node in entities]
        edges = [edge for _, _, _, links in passages for edge in links]
        Neo4jGraphStore._insert_nodes_tx(tx, nodes)
        Neo4jGraphStore._insert_edges_tx(tx, edges)
        rows = [
            dict(asdict(chunk), vector=vector, keys=[n.entity_key for n in entities])
            for chunk, vector, entities, _ in passages
        ]
        tx.run("""
            UNWIND $rows AS row
            MERGE (d:Document {document_id: row.document_id})
            SET d.name = row.document_name
            MERGE (c:Chunk {chunk_id: row.chunk_id})
            SET c.text = row.text, c.embedding = row.vector, c.model = $model,
                c.start_offset = row.start, c.end_offset = row.end
            MERGE (d)-[:HAS_CHUNK]->(c)
            WITH c, row
            UNWIND row.keys AS entityKey
            MATCH (e:GraphNode {entity_key: entityKey})
            MERGE (c)-[:MENTIONS]->(e)
        """, rows=rows, model=MODEL).consume()

    def search(self, vector: list[float], limit: int = 6) -> list[dict]:
        with self.driver.session() as session:
            return session.run("""
                CYPHER 25
                MATCH (c:Chunk)
                SEARCH c IN (
                    VECTOR INDEX chunk_embeddinggemma FOR $vector LIMIT $limit
                ) SCORE AS score
                MATCH (d:Document)-[:HAS_CHUNK]->(c)
                RETURN c.chunk_id AS name, c.text AS chunk, c.text AS summary,
                       [d.name] AS sources, c.start_offset AS offset, score
                ORDER BY score DESC, name
            """, vector=vector, limit=limit).data()
