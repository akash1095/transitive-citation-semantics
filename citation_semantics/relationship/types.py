"""
Relationship Type Definitions

Defines semantic relationship types between papers.
"""

from enum import Enum
from typing import Dict, List
from pydantic import BaseModel


class RelationshipType(str, Enum):
    """Semantic relationship types."""
    
    EXTENDS = "extends"
    APPLIES = "applies"
    CRITIQUES = "critiques"
    SURVEYS = "surveys"
    COMPARES = "compares"
    USES_DATASET = "uses_dataset"
    MOTIVATES = "motivates"
    PROVIDES_BACKGROUND = "provides_background"
    SIMILAR_APPROACH = "similar_approach"
    CONTRADICTS = "contradicts"


class RelationshipDirection(str, Enum):
    """Relationship direction."""
    
    FORWARD = "forward"
    BACKWARD = "backward"
    BIDIRECTIONAL = "bidirectional"


class Relationship(BaseModel):
    """Relationship between two papers."""
    
    from_paper: str
    to_paper: str
    type: RelationshipType
    confidence: float
    direction: RelationshipDirection
    extracted_by: str
    reasoning: str = ""
    
    class Config:
        use_enum_values = True

