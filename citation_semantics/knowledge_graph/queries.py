"""
Cypher Query Templates

Pre-defined Cypher queries for common operations.
"""

from typing import Dict


class QueryTemplates:
    """Collection of Cypher query templates."""
    
    # Paper queries
    CREATE_PAPER = """
    MERGE (p:Paper {paper_id: $paper_id})
    SET p.title = $title,
        p.abstract = $abstract,
        p.year = $year,
        p.venue = $venue,
        p.layer = $layer,
        p.citation_count = $citation_count,
        p.reference_count = $reference_count
    RETURN p
    """
    
    GET_PAPER_BY_ID = """
    MATCH (p:Paper {paper_id: $paper_id})
    RETURN p
    """
    
    GET_PAPERS_BY_LAYER = """
    MATCH (p:Paper {layer: $layer})
    RETURN p
    ORDER BY p.citation_count DESC
    """
    
    # Citation queries
    CREATE_CITATION = """
    MATCH (from:Paper {paper_id: $from_id})
    MATCH (to:Paper {paper_id: $to_id})
    MERGE (from)-[r:CITES {layer_from: $layer_from, layer_to: $layer_to}]->(to)
    RETURN r
    """
    
    GET_CITATIONS = """
    MATCH (from:Paper)-[r:CITES]->(to:Paper)
    WHERE from.layer = $layer_from AND to.layer = $layer_to
    RETURN from, r, to
    """
    
    # Relationship queries
    CREATE_RELATIONSHIP = """
    MATCH (from:Paper {paper_id: $from_id})
    MATCH (to:Paper {paper_id: $to_id})
    MERGE (from)-[r:HAS_RELATIONSHIP]->(to)
    SET r.type = $type,
        r.confidence = $confidence,
        r.direction = $direction,
        r.extracted_by = $extracted_by
    RETURN r
    """
    
    GET_RELATIONSHIPS_BY_TYPE = """
    MATCH (from:Paper)-[r:HAS_RELATIONSHIP {type: $type}]->(to:Paper)
    RETURN from, r, to
    """
    
    # Path queries
    FIND_RELATIONSHIP_PATHS = """
    MATCH path = (start:Paper {paper_id: $start_id})-[:HAS_RELATIONSHIP*1..$max_depth]->(end:Paper)
    WHERE ALL(r IN relationships(path) WHERE r.type = $relationship_type)
    RETURN path
    LIMIT $limit
    """
    
    # Author queries
    CREATE_AUTHOR = """
    MERGE (a:Author {author_id: $author_id})
    SET a.name = $name
    RETURN a
    """
    
    LINK_AUTHOR_TO_PAPER = """
    MATCH (p:Paper {paper_id: $paper_id})
    MATCH (a:Author {author_id: $author_id})
    MERGE (p)-[r:AUTHORED_BY {order: $order}]->(a)
    RETURN r
    """
    
    # Statistics queries
    GET_LAYER_STATISTICS = """
    MATCH (p:Paper {layer: $layer})
    RETURN 
        count(p) as paper_count,
        avg(p.citation_count) as avg_citations,
        max(p.citation_count) as max_citations
    """
    
    GET_RELATIONSHIP_STATISTICS = """
    MATCH ()-[r:HAS_RELATIONSHIP]->()
    RETURN 
        r.type as relationship_type,
        count(r) as count,
        avg(r.confidence) as avg_confidence
    ORDER BY count DESC
    """
    
    @staticmethod
    def get_query(query_name: str) -> str:
        """Get query template by name."""
        return getattr(QueryTemplates, query_name, "")

