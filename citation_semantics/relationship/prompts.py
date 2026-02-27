"""
Prompt Templates

Templates for LLM prompts used in relationship extraction.
"""

from typing import Dict, Any


class PromptTemplates:
    """Collection of prompt templates for relationship extraction."""
    
    SYSTEM_PROMPT = """You are an expert in analyzing academic papers and identifying semantic relationships between them.
Your task is to classify the relationship between two papers based on their titles and abstracts.

Relationship types:
- extends: Paper B extends the work of Paper A
- applies: Paper B applies methods from Paper A to a new domain
- critiques: Paper B critiques or challenges Paper A
- surveys: Paper B surveys or reviews Paper A
- compares: Paper B compares its work with Paper A
- uses_dataset: Paper B uses a dataset from Paper A
- motivates: Paper A motivates the research in Paper B
- provides_background: Paper A provides background for Paper B
- similar_approach: Paper B uses a similar approach to Paper A
- contradicts: Paper B contradicts findings from Paper A

Provide your answer as a JSON object with:
- type: the relationship type
- confidence: a score from 0.0 to 1.0
- reasoning: brief explanation
"""
    
    RELATIONSHIP_EXTRACTION_PROMPT = """Given two academic papers, identify the semantic relationship between them.

Paper A (cited paper):
Title: {paper_a_title}
Abstract: {paper_a_abstract}

Paper B (citing paper):
Title: {paper_b_title}
Abstract: {paper_b_abstract}

Citation direction: {direction}

Analyze the relationship and respond with a JSON object containing:
- type: the relationship type
- confidence: confidence score (0.0 to 1.0)
- reasoning: brief explanation of your classification
"""
    
    BATCH_RELATIONSHIP_PROMPT = """Analyze the relationships between the following paper pairs.
For each pair, identify the semantic relationship type.

{paper_pairs}

Respond with a JSON array of objects, each containing:
- pair_id: the pair identifier
- type: the relationship type
- confidence: confidence score (0.0 to 1.0)
"""
    
    @staticmethod
    def format_relationship_prompt(
        paper_a: Dict[str, Any],
        paper_b: Dict[str, Any],
        direction: str = "forward"
    ) -> str:
        """
        Format relationship extraction prompt.
        
        Args:
            paper_a: First paper metadata
            paper_b: Second paper metadata
            direction: Citation direction
            
        Returns:
            Formatted prompt string
        """
        return PromptTemplates.RELATIONSHIP_EXTRACTION_PROMPT.format(
            paper_a_title=paper_a.get("title", "Unknown"),
            paper_a_abstract=paper_a.get("abstract", "No abstract available"),
            paper_b_title=paper_b.get("title", "Unknown"),
            paper_b_abstract=paper_b.get("abstract", "No abstract available"),
            direction=direction
        )
    
    @staticmethod
    def format_batch_prompt(paper_pairs: list) -> str:
        """
        Format batch relationship extraction prompt.
        
        Args:
            paper_pairs: List of paper pair dictionaries
            
        Returns:
            Formatted prompt string
        """
        pairs_text = "\n\n".join([
            f"Pair {i+1}:\n"
            f"Paper A: {pair['paper_a']['title']}\n"
            f"Paper B: {pair['paper_b']['title']}"
            for i, pair in enumerate(paper_pairs)
        ])
        
        return PromptTemplates.BATCH_RELATIONSHIP_PROMPT.format(
            paper_pairs=pairs_text
        )

