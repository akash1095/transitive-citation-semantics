"""
Relationship Schema

Pydantic models for semantic relationship extraction based on the
Direction-Aware Citation Relationship Taxonomy (6 types).
"""

from typing import List, Literal
from pydantic import BaseModel, Field


# Relationship type definitions from taxonomy
BACKWARD_TYPES = ["Builds-Upon", "Originates", "Investigates"]
FORWARD_TYPES = ["Advances", "Transfers", "Benchmarks", "Investigates"]
ALL_TYPES = [
    "Builds-Upon",
    "Originates",
    "Advances",
    "Transfers",
    "Benchmarks",
    "Investigates",
]

# Type definitions with descriptions
RELATIONSHIP_DEFINITIONS = {
    "Builds-Upon": {
        "direction": "backward",
        "definition": "Seed paper adopts, extends, or implements methodological components from the referenced work",
        "layers": ["L-2→L-1", "L-1→L0"],
    },
    "Originates": {
        "direction": "backward",
        "definition": "Seed paper addresses a problem, gap, or limitation explicitly identified in the referenced work",
        "layers": ["L-2→L-1", "L-1→L0"],
    },
    "Advances": {
        "direction": "forward",
        "definition": "Citing paper refines, modifies, or generalizes the seed's methodology within the same domain",
        "layers": ["L0→L+1", "L+1→L+2"],
    },
    "Transfers": {
        "direction": "forward",
        "definition": "Citing paper applies or adapts the seed's methodology to a different domain or modality",
        "layers": ["L0→L+1", "L+1→L+2"],
    },
    "Benchmarks": {
        "direction": "forward",
        "definition": "Citing paper conducts empirical performance comparison against the seed with quantitative evidence",
        "layers": ["L0→L+1", "L+1→L+2"],
    },
    "Investigates": {
        "direction": "bidirectional",
        "definition": "Paper conducts systematic analytical investigation examining properties, behaviors, or limitations",
        "layers": ["L-2→L-1", "L-1→L0", "L0→L+1", "L+1→L+2"],
    },
}


class Relationship(BaseModel):
    """Represents a single semantic relationship between two research papers."""

    type: Literal[
        "Builds-Upon",
        "Originates",
        "Advances",
        "Transfers",
        "Benchmarks",
        "Investigates",
    ] = Field(
        ..., description="The type of semantic relationship from the 6-type taxonomy"
    )

    confidence: Literal["high", "low"] = Field(
        ..., description="Confidence level of the identified relationship"
    )

    evidence: str = Field(
        ...,
        description="Specific text or reasoning from the abstracts/context supporting this relationship (max 30 words)",
    )

    explanation: str = Field(
        ...,
        description="Brief explanation of why this relationship exists between the papers (max 30 words)",
    )


class RelationshipAnalysis(BaseModel):
    """Complete analysis of semantic relationships between two research papers.

    Note: Relationships are NOT mutually exclusive. A single citation can have
    multiple relationship types (e.g., both Transfers and Benchmarks).
    """

    relationships: List[Relationship] = Field(
        default_factory=list,
        description="List of identified semantic relationships (can be multiple)",
    )


def get_types_for_direction(direction: str) -> List[str]:
    """Get applicable relationship types for a given direction.

    Args:
        direction: Either 'backward' or 'forward'

    Returns:
        List of applicable relationship type names
    """
    if direction == "backward":
        return BACKWARD_TYPES
    elif direction == "forward":
        return FORWARD_TYPES
    else:
        raise ValueError(
            f"Invalid direction: {direction}. Must be 'backward' or 'forward'"
        )


def determine_direction(layer_from: int, layer_to: int) -> str:
    """Determine citation direction based on layer numbers.

    Simple rule:
    - If any layer < 0 (has negative layer) → backward
    - If both layers >= 0 (no negative layer) → forward

    Args:
        layer_from: Layer of citing paper
        layer_to: Layer of cited paper

    Returns:
        'backward' if any layer is negative, 'forward' otherwise

    Examples:
        L-1 → L-2: backward (min = -2 < 0)
        L-1 → L0: backward (min = -1 < 0)
        L0 → L-1: backward (min = -1 < 0)
        L+1 → L0: forward (min = 0 >= 0)
        L+1 → L+1: forward (min = 1 >= 0)
    """
    return "backward" if min(layer_from, layer_to) < 0 else "forward"
