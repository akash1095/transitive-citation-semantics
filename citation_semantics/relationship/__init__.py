"""
Relationship Extraction Module

LLM-based semantic relationship extraction with 6-type taxonomy:
- Direction-aware relationship classification (backward/forward)
- OpenAI-compatible LLM support (vLLM via Vast.ai)
- Multi-label relationship extraction
- Prompt evaluation and testing

Relationship Types:
- Backward: Builds-Upon, Originates, Investigates
- Forward: Advances, Transfers, Benchmarks, Investigates
"""

from citation_semantics.relationship.extractor import RelationshipExtractor
from citation_semantics.relationship.openai_client import OpenAIClient, OpenAIConfig
from citation_semantics.relationship.schema import (
    Relationship,
    RelationshipAnalysis,
    BACKWARD_TYPES,
    FORWARD_TYPES,
    ALL_TYPES,
    get_types_for_direction,
    determine_direction,
)
from citation_semantics.relationship.prompts import (
    SYSTEM_PROMPT,
    BACKWARD_PROMPT_WITH_CONTEXT,
    FORWARD_PROMPT_WITH_CONTEXT,
    format_prompt,
)

__all__ = [
    # Main classes
    "RelationshipExtractor",
    "OpenAIClient",
    "OpenAIConfig",
    # Schema
    "Relationship",
    "RelationshipAnalysis",
    # Type lists
    "BACKWARD_TYPES",
    "FORWARD_TYPES",
    "ALL_TYPES",
    # Helper functions
    "get_types_for_direction",
    "determine_direction",
    # Prompts
    "SYSTEM_PROMPT",
    "format_prompt",
]
