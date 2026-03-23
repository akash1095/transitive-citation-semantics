"""
Graph Schema Definitions

Defines the Neo4j graph schema for papers and relationships.
Simplified schema with only Paper nodes.
"""

from typing import Dict, List


class GraphSchema:
    """Neo4j graph schema definitions - simplified to only Paper nodes."""

    # Node labels
    PAPER = "Paper"

    # Relationship types
    CITES = "CITES"
    HAS_RELATIONSHIP = "HAS_RELATIONSHIP"

    @staticmethod
    def get_constraints() -> List[str]:
        """Get constraint creation queries."""
        return [
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE",
        ]

    @staticmethod
    def get_indexes() -> List[str]:
        """Get index creation queries."""
        return [
            "CREATE INDEX paper_layer IF NOT EXISTS FOR (p:Paper) ON (p.layer)",
            "CREATE INDEX paper_year IF NOT EXISTS FOR (p:Paper) ON (p.year)",
            "CREATE INDEX paper_title IF NOT EXISTS FOR (p:Paper) ON (p.title)",
        ]

    @staticmethod
    def get_paper_properties() -> Dict[str, str]:
        """Get paper node properties."""
        return {
            "paper_id": "String - Unique paper identifier",
            "title": "String - Paper title",
            "abstract": "String - Paper abstract",
            "year": "Integer - Publication year",
            "venue": "String - Publication venue (stored as property)",
            "layer": "Integer - Citation layer (L-2 to L+2)",
            "citation_count": "Integer - Number of citations",
            "reference_count": "Integer - Number of references",
            "fields_of_study": "List[String] - Academic fields (e.g., ['Computer Science', 'Mathematics'])",
            "publication_types": "List[String] - Publication types (e.g., ['Journal Article', 'Review'])",
        }

    @staticmethod
    def get_relationship_properties() -> Dict[str, Dict[str, str]]:
        """Get relationship properties."""
        return {
            "CITES": {
                "layer_from": "Integer - Source paper layer",
                "layer_to": "Integer - Target paper layer",
                "contexts": "List[String] - Citation contexts from S2 API",
                "intents": "List[String] - Citation intents from S2 API",
                "is_influential": "Boolean - Whether citation is influential",
            },
            "HAS_RELATIONSHIP": {
                "type": "String - Relationship type (extends, applies, etc.)",
                "confidence": "Float - Confidence score (0.0 to 1.0)",
                "direction": "String - forward, backward, or bidirectional",
                "extracted_by": "String - LLM model used for extraction",
            },
        }

    @staticmethod
    def initialize_schema(neo4j_client) -> None:
        """
        Initialize schema with constraints and indexes.

        Args:
            neo4j_client: Neo4jClient instance
        """
        # Create constraints
        for constraint in GraphSchema.get_constraints():
            try:
                neo4j_client.execute_query(constraint)
            except Exception as e:
                # Constraint might already exist
                pass

        # Create indexes
        for index in GraphSchema.get_indexes():
            try:
                neo4j_client.execute_query(index)
            except Exception as e:
                # Index might already exist
                pass
