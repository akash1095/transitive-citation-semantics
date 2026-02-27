"""
Relationship Extraction Module

LLM-based semantic relationship extraction:
- Direction-aware relationship classification
- Support for Ollama and Groq LLM providers
- Configurable relationship types
- Prompt templates
"""

from citation_semantics.relationship.extractor import RelationshipExtractor
from citation_semantics.relationship.llm_client import LLMClient
from citation_semantics.relationship.types import RelationshipType

__all__ = [
    "RelationshipExtractor",
    "LLMClient",
    "RelationshipType",
]

