"""
Data Sources Module

Handles data acquisition from external sources:
- Semantic Scholar API client
- Local caching for API responses
- Rate limiting and error handling
"""

from citation_semantics.data_sources.semantic_scholar import SemanticScholarClient
from citation_semantics.data_sources.cache_manager import CacheManager

__all__ = [
    "SemanticScholarClient",
    "CacheManager",
]

