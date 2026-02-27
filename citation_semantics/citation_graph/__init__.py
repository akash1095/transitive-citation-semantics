"""
Citation Graph Module

Constructs multi-layer citation graphs from a seed paper:
- L0: Seed paper
- L-1, L-2: Backward citations (references)
- L+1, L+2: Forward citations (citing papers)
"""

from citation_semantics.citation_graph.graph_builder import CitationGraphBuilder
from citation_semantics.citation_graph.layer_constructor import LayerConstructor
from citation_semantics.citation_graph.traversal import GraphTraversal

__all__ = [
    "CitationGraphBuilder",
    "LayerConstructor",
    "GraphTraversal",
]

