"""
Knowledge Graph Module

Neo4j-based knowledge graph for storing and querying citation data:
- Graph schema definitions
- Neo4j client and operations
- Cypher query templates
- Visualization utilities
"""

from citation_semantics.knowledge_graph.neo4j_client import Neo4jClient
from citation_semantics.knowledge_graph.schema import GraphSchema
from citation_semantics.knowledge_graph.queries import QueryTemplates

__all__ = [
    "Neo4jClient",
    "GraphSchema",
    "QueryTemplates",
]

