"""
Neo4j Client

Handles connection and operations with Neo4j database.
"""

from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase, Driver, Session
from loguru import logger
from citation_semantics.knowledge_graph.queries import QueryTemplates


class Neo4jClient:
    """Client for interacting with Neo4j knowledge graph."""

    @staticmethod
    def process_contexts_with_intent(
        contexts_with_intent: Optional[List[Dict[str, Any]]],
    ) -> tuple[List[str], List[str]]:
        """
        Process contextsWithIntent field from Semantic Scholar API.

        Handles edge cases:
        - None or empty list
        - Missing 'context' or 'intents' keys
        - Empty 'intents' lists
        - Invalid data types

        Args:
            contexts_with_intent: List of context-intent pairs from S2 API

        Returns:
            Tuple of (contexts, intents) where:
            - contexts: List of citation context strings (empty if none)
            - intents: List of unique intent strings (empty if none)

        Example:
            >>> # Normal case
            >>> data = [
            ...     {"context": "Text [39].", "intents": ["method"]},
            ...     {"context": "More text.", "intents": []}
            ... ]
            >>> contexts, intents = Neo4jClient.process_contexts_with_intent(data)
            >>> contexts
            ['Text [39].', 'More text.']
            >>> intents
            ['method']

            >>> # Empty case
            >>> Neo4jClient.process_contexts_with_intent([])
            ([], [])

            >>> # None case
            >>> Neo4jClient.process_contexts_with_intent(None)
            ([], [])
        """
        # Handle None or empty list
        if not contexts_with_intent:
            return [], []

        # Extract contexts - filter out empty/None values
        contexts = [
            item.get("context", "")
            for item in contexts_with_intent
            if isinstance(item, dict) and item.get("context")
        ]

        # Extract and flatten intents - filter out empty lists and None values
        all_intents = [
            intent
            for item in contexts_with_intent
            if isinstance(item, dict)
            for intent in item.get("intents", [])
            if intent
        ]

        # Remove duplicates while preserving order
        intents = list(dict.fromkeys(all_intents))

        return contexts, intents

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "",
        database: str = "neo4j",
    ):
        """
        Initialize Neo4j client.

        Args:
            uri: Neo4j connection URI
            user: Neo4j username
            password: Neo4j password
            database: Database name
        """
        self.uri = uri
        self.user = user
        self.database = database
        self._driver: Optional[Driver] = None
        self._password = password

        logger.info(f"Neo4j client initialized for {uri}")

    def connect(self) -> None:
        """Establish connection to Neo4j."""
        try:
            self._driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self._password)
            )
            # Test connection
            self._driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self) -> None:
        """Close Neo4j connection."""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j connection closed")

    def execute_query(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query.

        Args:
            query: Cypher query string
            parameters: Query parameters

        Returns:
            List of result records
        """
        if not self._driver:
            self.connect()

        with self._driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def add_paper_from_json(
        self,
        paper_json: Dict[str, Any],
        layer: Optional[int] = None,
        return_paper_id: bool = False,
    ) -> Optional[str]:
        """
        Add a paper node from Semantic Scholar JSON response.

        Args:
            paper_json: Paper data from Semantic Scholar API
            layer: Citation layer (L-2 to L+2)
            return_paper_id: Whether to return the paper ID

        Returns:
            Paper ID if return_paper_id=True, else None
        """

        paper_id = paper_json.get("paperId")
        if not paper_id:
            logger.warning("Paper JSON missing paperId")
            return None

        # Extract paper properties
        params = {
            "paper_id": paper_id,
            "title": paper_json.get("title", ""),
            "abstract": paper_json.get("abstract", ""),
            "year": paper_json.get("year"),
            "venue": paper_json.get("venue", ""),
            "layer": layer,
            "citation_count": paper_json.get("citationCount", 0),
            "reference_count": paper_json.get("referenceCount", 0),
            "fields_of_study": paper_json.get("fieldsOfStudy", []),
            "publication_types": paper_json.get("publicationTypes", []),
        }

        # Create paper node
        self.execute_query(QueryTemplates.CREATE_PAPER, params)
        logger.debug(f"Added paper: {params['title'][:50]}... (layer={layer})")

        return paper_id if return_paper_id else None

    def add_citation_relationship(
        self,
        newer_paper_id: str,
        older_paper_id: str,
        layer_from: Optional[int] = None,
        layer_to: Optional[int] = None,
        contexts: Optional[List[str]] = None,
        intents: Optional[List[str]] = None,
        is_influential: Optional[bool] = None,
    ) -> None:
        """
        Add a citation relationship between two papers.

        Creates a relationship pointing from older to newer paper (timeline flow).
        Example: (L-1)-[:CITES]->(L0) means L-1's work flows into L0.

        Args:
            newer_paper_id: ID of the newer paper (the one citing)
            older_paper_id: ID of the older paper (the one being cited)
            layer_from: Layer of newer paper
            layer_to: Layer of older paper
            contexts: Citation contexts from S2 API
            intents: Citation intents from S2 API
            is_influential: Whether citation is influential
        """
        from citation_semantics.knowledge_graph.queries import QueryTemplates

        # Swap parameters so from=older, to=newer (arrow points forward in time)
        params = {
            "from_id": older_paper_id,  # older paper (source)
            "to_id": newer_paper_id,    # newer paper (target)
            "layer_from": layer_to,     # older paper's layer
            "layer_to": layer_from,     # newer paper's layer
        }

        # Add metadata if provided
        if contexts or intents or is_influential is not None:
            # Store as properties on the relationship
            query = """
            MATCH (from:Paper {paper_id: $from_id})
            MATCH (to:Paper {paper_id: $to_id})
            MERGE (from)-[r:CITES]->(to)
            SET r.layer_from = $layer_from,
                r.layer_to = $layer_to,
                r.contexts = $contexts,
                r.intents = $intents,
                r.is_influential = $is_influential
            RETURN r
            """
            params.update(
                {
                    "contexts": contexts or [],
                    "intents": intents or [],
                    "is_influential": is_influential,
                }
            )
            self.execute_query(query, params)
        else:
            self.execute_query(QueryTemplates.CREATE_CITATION, params)

        logger.debug(
            f"Added citation: {older_paper_id[:8]}... -> {newer_paper_id[:8]}... (older->newer)"
        )

    def get_papers_by_layer(self, layer: int) -> List[Dict[str, Any]]:
        """Get all papers in a specific layer."""
        # Placeholder implementation
        logger.info(f"Fetching papers from layer {layer}")
        return []

    def get_layer_relationships(
        self, layer_from: int, layer_to: int
    ) -> List[Dict[str, Any]]:
        """Get relationships between two layers."""
        # Placeholder implementation
        logger.info(f"Fetching relationships from layer {layer_from} to {layer_to}")
        return []

    def find_relationship_paths(
        self, start_paper: str, relationship_type: str, max_depth: int = 3
    ) -> List[List[Dict[str, Any]]]:
        """Find relationship propagation paths."""
        # Placeholder implementation
        logger.info(f"Finding paths from {start_paper} with type {relationship_type}")
        return []

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def get_unprocessed_citation_pairs(
        self,
        min_citation_count: int = 0,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get citation pairs that haven't been processed for semantic relationships.

        Returns triplets where CITES relationship exists but no semantic relationship
        has been extracted yet (no Builds-Upon, Originates, Advances, etc.).

        Args:
            min_citation_count: Minimum citation count for either paper
            head_min_year: Minimum year for citing paper
            tail_min_year: Minimum year for cited paper
            limit: Maximum number of pairs to return (None = unlimited)

        Returns:
            List of dictionaries with citing/cited paper info and citation metadata
        """
        # After fix: (older)-[:CITES]->(newer)
        # So: older paper cites/references newer paper? NO!
        # Actually: older paper's work flows into newer paper
        # The newer paper is the one that cites the older paper
        # So we need: (older)-[:CITES]->(newer) where newer is citing, older is cited
        query = """
        MATCH (older:Paper)-[cites:CITES]->(newer:Paper)
        WHERE older.abstract IS NOT NULL
          AND newer.abstract IS NOT NULL
        """

        # Check that no semantic relationship exists
        query += """
          AND NOT EXISTS {
              MATCH (older)-[r]-(newer)
              WHERE type(r) IN [
                'BUILDS_UPON', 'ORIGINATES', 'ADVANCES',
                'TRANSFERS', 'BENCHMARKS', 'INVESTIGATES'
              ]
          }

        RETURN newer.paper_id AS citing_id,
               newer.title AS citing_title,
               newer.abstract AS citing_abstract,
               newer.layer AS citing_layer,
               newer.year AS citing_year,
               older.paper_id AS cited_id,
               older.title AS cited_title,
               older.abstract AS cited_abstract,
               older.layer AS cited_layer,
               older.year AS cited_year,
               cites.contexts AS citation_contexts,
               cites.intents AS citation_intents
        ORDER BY newer.citation_count DESC, older.citation_count DESC
        """

        if limit is not None:
            query += f"\nLIMIT {limit}"

        params = {
            "min_citation_count": min_citation_count,
        }

        results = self.execute_query(query, params)
        logger.info(f"Found {len(results)} unprocessed citation pairs")
        return results

    def save_semantic_relationship(
        self,
        newer_paper_id: str,
        older_paper_id: str,
        relationship_type: str,
        confidence: str,
        evidence: str,
        explanation: str,
        extracted_by: str = "ollama",
    ) -> None:
        """
        Save a semantic relationship between two papers.

        Creates a directed relationship edge pointing from older to newer paper.
        Example: (L-1)-[:BUILDS_UPON]->(L0) means L-1's work is built upon by L0.
        Uses MERGE to avoid duplicates.

        Args:
            newer_paper_id: Paper ID of newer paper (the one citing)
            older_paper_id: Paper ID of older paper (the one being cited)
            relationship_type: Type (Builds-Upon, Originates, Advances, etc.)
            confidence: Confidence level (high, low)
            evidence: Evidence text from abstract/context
            explanation: Explanation of why this relationship exists
            extracted_by: Model/method used for extraction
        """
        # Convert relationship type to Neo4j label format
        # "Builds-Upon" -> "BUILDS_UPON"
        relation_label = relationship_type.upper().replace("-", "_")

        # Create relationship from older to newer (timeline flow)
        query = f"""
        MATCH (older:Paper {{paper_id: $older_id}})
        MATCH (newer:Paper {{paper_id: $newer_id}})
        MERGE (older)-[r:{relation_label}]->(newer)
        ON CREATE SET
            r.confidence = $confidence,
            r.evidence = $evidence,
            r.explanation = $explanation,
            r.extracted_by = $extracted_by,
            r.created_at = datetime()
        ON MATCH SET
            r.confidence = CASE
                WHEN $confidence = 'high' THEN $confidence
                ELSE r.confidence
            END,
            r.updated_at = datetime()
        RETURN r
        """

        params = {
            "newer_id": newer_paper_id,
            "older_id": older_paper_id,
            "confidence": confidence,
            "evidence": evidence,
            "explanation": explanation,
            "extracted_by": extracted_by,
        }

        self.execute_query(query, params)
        logger.debug(
            f"Saved {relationship_type}: {older_paper_id[:8]}... -> {newer_paper_id[:8]}... (older->newer)"
        )

    def save_multiple_relationships(
        self,
        newer_paper_id: str,
        older_paper_id: str,
        relationships: List[Dict[str, str]],
        extracted_by: str = "ollama",
    ) -> int:
        """
        Save multiple semantic relationships for a single citation pair.

        Args:
            newer_paper_id: Paper ID of newer paper (the one citing)
            older_paper_id: Paper ID of older paper (the one being cited)
            relationships: List of relationship dicts with type, confidence, evidence, explanation
            extracted_by: Model/method used for extraction

        Returns:
            Number of relationships saved
        """
        count = 0
        for rel in relationships:
            # Skip "No-Relation" if present
            if rel.get("type", "").upper().replace("-", "_") == "NO_RELATION":
                continue

            self.save_semantic_relationship(
                newer_paper_id=newer_paper_id,
                older_paper_id=older_paper_id,
                relationship_type=rel["type"],
                confidence=rel["confidence"],
                evidence=rel["evidence"],
                explanation=rel["explanation"],
                extracted_by=extracted_by,
            )
            count += 1

        return count

    def get_relationship_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about extracted semantic relationships.

        Returns:
            Dictionary with counts by relationship type and overall stats
        """
        # After fix: (older)-[r]->(newer)
        query = """
        MATCH (older:Paper)-[r]->(newer:Paper)
        WHERE type(r) IN [
            'BUILDS_UPON', 'ORIGINATES', 'ADVANCES',
            'TRANSFERS', 'BENCHMARKS', 'INVESTIGATES'
        ]
        RETURN type(r) AS relationship_type, count(r) AS count
        ORDER BY count DESC
        """

        results = self.execute_query(query)

        stats = {
            "by_type": {r["relationship_type"]: r["count"] for r in results},
            "total": sum(r["count"] for r in results),
        }

        # Get total citation pairs (older->newer after fix)
        total_query = """
        MATCH (older:Paper)-[:CITES]->(newer:Paper)
        WHERE older.abstract IS NOT NULL
          AND newer.abstract IS NOT NULL
        RETURN count(*) AS total_pairs
        """
        total_result = self.execute_query(total_query)
        stats["total_citation_pairs"] = (
            total_result[0]["total_pairs"] if total_result else 0
        )

        # Calculate coverage
        if stats["total_citation_pairs"] > 0:
            stats["coverage_pct"] = (
                stats["total"] / stats["total_citation_pairs"]
            ) * 100
        else:
            stats["coverage_pct"] = 0.0

        return stats
