"""
Transitive Citation Semantics Framework

A framework for analyzing how semantic relationship types propagate across 
citation generations in scientific literature. Constructs five-layer citation 
graphs (L-2 through L+2) and classifies relationships using direction-aware 
Large Language Models.

Main Components:
- citation_graph: Build multi-layer citation graphs
- knowledge_graph: Neo4j-based knowledge graph storage
- data_sources: Semantic Scholar API integration
- relationship: LLM-based relationship extraction
- evaluation: Evaluation framework with Claude Sonnet 4.5
"""

__version__ = "0.1.0"
__author__ = "Akash Sujith"

from citation_semantics.config import Config

__all__ = [
    "Config",
    "__version__",
]

