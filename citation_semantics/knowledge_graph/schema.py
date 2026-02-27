"""
Graph Schema Definitions

Defines the Neo4j graph schema for papers, authors, venues, and relationships.
"""

from typing import Dict, List


class GraphSchema:
    """Neo4j graph schema definitions."""
    
    # Node labels
    PAPER = "Paper"
    AUTHOR = "Author"
    VENUE = "Venue"
    
    # Relationship types
    CITES = "CITES"
    HAS_RELATIONSHIP = "HAS_RELATIONSHIP"
    AUTHORED_BY = "AUTHORED_BY"
    PUBLISHED_IN = "PUBLISHED_IN"
    
    @staticmethod
    def get_constraints() -> List[str]:
        """Get constraint creation queries."""
        return [
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE",
            "CREATE CONSTRAINT author_id IF NOT EXISTS FOR (a:Author) REQUIRE a.author_id IS UNIQUE",
            "CREATE CONSTRAINT venue_id IF NOT EXISTS FOR (v:Venue) REQUIRE v.venue_id IS UNIQUE",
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
            "venue": "String - Publication venue",
            "layer": "Integer - Citation layer (L-2 to L+2)",
            "citation_count": "Integer - Number of citations",
            "reference_count": "Integer - Number of references",
        }
    
    @staticmethod
    def get_relationship_properties() -> Dict[str, Dict[str, str]]:
        """Get relationship properties."""
        return {
            "CITES": {
                "layer_from": "Integer - Source paper layer",
                "layer_to": "Integer - Target paper layer",
            },
            "HAS_RELATIONSHIP": {
                "type": "String - Relationship type (extends, applies, etc.)",
                "confidence": "Float - Confidence score (0.0 to 1.0)",
                "direction": "String - forward, backward, or bidirectional",
                "extracted_by": "String - LLM model used for extraction",
            },
            "AUTHORED_BY": {
                "order": "Integer - Author order in paper",
            },
            "PUBLISHED_IN": {},
        }
    
    @staticmethod
    def initialize_schema(neo4j_client) -> None:
        """Initialize schema with constraints and indexes."""
        # Placeholder implementation
        pass

