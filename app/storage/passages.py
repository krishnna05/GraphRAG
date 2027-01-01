"""Neo4j storage for passages and their extracted graph."""
from dataclasses import asdict
from app.storage.lexical import lucene_terms

from app.services.embeddings import Space
from app.storage.neo4j_store import Neo4jGraphStore


class PassageStore:
    def __init__(self, graph: Neo4jGraphStore, space: Space | None = Space.OLLAMA):
        self.space = space
        self.driver = graph.db_driver
        with self.driver.session() as session:
            for statement in (
                "CREATE CONSTRAINT passage_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
                "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
            ):
                session.run(statement).consume()
            session.run(
                "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]"
            ).consume()
            session.run("CALL db.awaitIndex('chunk_text', 60)").consume()
            if space is None:
                return
            session.run(f"""CREATE VECTOR INDEX {space.index} IF NOT EXISTS
                    FOR (c:Chunk) ON c.{space.field} OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {space.dimensions}, `vector.similarity_function`: 'cosine'}}}}""").consume()
            session.run(f"CALL db.awaitIndex('{space.index}', 60)").consume()

    def save(self, passages):
        with self.driver.session() as session:
            session.execute_write(self._write, passages)

    def _write(self, tx, passages):
        vector_update = ""
        if self.space:
            field = self.space.field
            vector_update = f"c.{field} = row.vector, c.{field}_model = $model,"
        nodes = [node for _, _, entities, _ in passages for node in entities]
        edges = [edge for _, _, _, links in passages for edge in links]
        Neo4jGraphStore._insert_nodes_tx(tx, nodes)
        Neo4jGraphStore._insert_edges_tx(tx, edges)
        rows = [
            dict(asdict(chunk), vector=vector, keys=[n.entity_key for n in entities])
            for chunk, vector, entities, _ in passages
        ]
        tx.run(f"""
            UNWIND $rows AS row
            MERGE (d:Document {{document_id: row.document_id}})
            SET d.name = row.document_name
            MERGE (c:Chunk {{chunk_id: row.chunk_id}})
            SET c.text = row.text, {vector_update}
                c.start_offset = row.start, c.end_offset = row.end
            MERGE (d)-[:HAS_CHUNK]->(c)
            WITH c, row
            UNWIND row.keys AS entityKey
            MATCH (e:GraphNode {{entity_key: entityKey}})
            MERGE (c)-[:MENTIONS]->(e)
        """, rows=rows, model=self.space.model if self.space else None).consume()

    def _require_space(self) -> Space:
        if self.space is None:
            raise ValueError("Passage retrieval requires a configured embedding space.")
        return self.space

    def search(self, vector: list[float], limit: int = 6) -> list[dict]:
        space = self._require_space()
        if len(vector) != space.dimensions:
            raise ValueError("Vector dimensions do not match the selected index.")
        with self.driver.session() as session:
            return session.run(f"""
                CYPHER 25
                MATCH (c:Chunk)
                SEARCH c IN (
                    VECTOR INDEX {space.index} FOR $vector LIMIT $limit
                ) SCORE AS score
                MATCH (d:Document)-[:HAS_CHUNK]->(c)
                RETURN c.chunk_id AS name, c.text AS chunk, c.text AS summary,
                       [d.name] AS sources, c.start_offset AS offset, score
                ORDER BY score DESC, name
            """, vector=vector, limit=limit).data()

    def fulltext(self, question: str, limit: int = 20) -> list[dict]:
        query = lucene_terms(question)
        if not query:
            return []
        with self.driver.session() as session:
            return session.run(f"""
                CALL db.index.fulltext.queryNodes('chunk_text', $terms)
                YIELD node AS c, score AS relevance
                WHERE c.{self._require_space().field} IS NOT NULL
                MATCH (d:Document)-[:HAS_CHUNK]->(c)
                RETURN c.chunk_id AS name, c.text AS chunk, [d.name] AS sources,
                       c.start_offset AS offset, relevance
                ORDER BY relevance DESC, name LIMIT $limit
            """, terms=query, limit=limit).data()

    def expand(self, seeds: list[str], limit: int = 20) -> list[dict]:
        """Prefer shorter paths, then higher-ranked seeds. Keep one path per chunk."""
        with self.driver.session() as session:
            return session.run(f"""
                UNWIND range(0, size($seeds)-1) AS priority
                MATCH (seed:Chunk {{chunk_id: $seeds[priority]}})-[:MENTIONS]->(root:GraphNode)
                CALL (root) {{
                    MATCH p=(root)-[:LINKED_TO*1..2]-(target:GraphNode)
                    WHERE target <> root
                    RETURN p, target LIMIT 50
                }}
                MATCH (target)<-[:MENTIONS]-(c:Chunk)<-[:HAS_CHUNK]-(d:Document)
                WHERE c.{self._require_space().field} IS NOT NULL AND c.chunk_id <> $seeds[priority]
                WITH c, d, priority, length(p) AS hops,
                     [r IN relationships(p) |
                        startNode(r).name + ' -' + r.type + '-> ' + endNode(r).name] AS route
                ORDER BY hops, priority, route
                WITH c, d, head(collect({{hops: hops, priority: priority, route: route}})) AS best
                RETURN c.chunk_id AS name, c.text AS chunk, [d.name] AS sources,
                       c.start_offset AS offset, best.route AS path
                ORDER BY best.hops, best.priority, name LIMIT $limit
            """, seeds=seeds, limit=limit).data()
