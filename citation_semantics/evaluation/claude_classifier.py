"""
Claude Independent Classification

Classifies citation relationships using Claude WITHOUT showing Qwen3 predictions.
Uses the same prompt templates as Qwen3 for fair comparison.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

from citation_semantics.evaluation.anthropic_client import AnthropicClient
from citation_semantics.relationship.prompts import (
    BACKWARD_PROMPT_WITH_CONTEXT,
    FORWARD_PROMPT_WITH_CONTEXT, SYSTEM_PROMPT,
)


class ClaudeClassifier:
    """Independent classification using Claude API."""

    def __init__(
        self,
        anthropic_client: AnthropicClient,
        model: str = "claude-sonnet-4-20250514",
    ):
        """
        Initialize Claude classifier.

        Args:
            anthropic_client: Anthropic API client
            model: Claude model name
        """
        self.anthropic_client = anthropic_client
        self.model = model
        logger.info(f"Claude classifier initialized with model: {model}")

    def determine_direction(self, citing_layer: int, cited_layer: int) -> str:
        """
        Determine relationship direction based on paper layers.

        This MUST match the logic in citation_semantics/relationship/schema.py:determine_direction()
        to ensure consistency between Qwen3 inference and Claude evaluation.

        Simple rule:
        - If any layer < 0 (has negative layer) → backward
        - If both layers >= 0 (no negative layer) → forward

        Args:
            citing_layer: Layer of citing paper
            cited_layer: Layer of cited paper

        Returns:
            "backward" or "forward"

        Examples:
            L-2 → L-1: backward (min = -2 < 0)
            L-1 → L0: backward (min = -1 < 0)
            L0 → L+1: forward (min = 0 >= 0)
            L+1 → L+2: forward (min = 1 >= 0)
        """
        return "backward" if min(citing_layer, cited_layer) < 0 else "forward"

    def create_classification_prompt(
        self,
        citing_title: str,
        citing_abstract: str,
        cited_title: str,
        cited_abstract: str,
        citing_layer: int,
        cited_layer: int,
        citation_contexts: Optional[List[str]] = None,
    ) -> str:
        """
        Create classification prompt using same templates as Qwen3.

        Args:
            citing_title: Title of citing paper
            citing_abstract: Abstract of citing paper
            cited_title: Title of cited paper
            cited_abstract: Abstract of cited paper
            citing_layer: Layer of citing paper
            cited_layer: Layer of cited paper
            citation_contexts: Optional citation context snippets

        Returns:
            Formatted prompt (backward or forward)
        """
        direction = self.determine_direction(citing_layer, cited_layer)

        # Format citation context
        context_text = (
            "\n".join(f"- {ctx}" for ctx in citation_contexts if ctx)
            if citation_contexts
            else "Not available"
        )

        # Use the appropriate prompt template
        if direction == "backward":
            prompt = BACKWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
            )
        else:  # forward
            prompt = FORWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
            )

        return prompt

    def submit_batch_classification(
        self,
        edges: List[Dict[str, Any]],
        output_dir: str = "./data/comparison_batches",
    ) -> str:
        """
        Submit batch classification to Claude API.

        Args:
            edges: List of sampled edges with Qwen3 predictions
            output_dir: Directory to save batch metadata

        Returns:
            Batch ID for tracking
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Create batch requests
        requests = []
        for edge in edges:
            prompt = self.create_classification_prompt(
                citing_title=edge["citing_title"],
                citing_abstract=edge["citing_abstract"],
                cited_title=edge["cited_title"],
                cited_abstract=edge["cited_abstract"],
                citing_layer=edge["citing_layer"],
                cited_layer=edge["cited_layer"],
                citation_contexts=edge.get("citation_contexts"),
            )

            request = {
                "custom_id": f"edge_{edge['edge_id']}",
                "params": {
                    "model": self.model,
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    # "top_p": 0.95,
                    "messages": [
                        {"role": "user", "content": SYSTEM_PROMPT +"\n\n" + prompt}],
                },
            }
            requests.append(request)

        # Submit batch
        logger.info(f"Submitting batch with {len(requests)} classification requests...")
        batch_id = self.anthropic_client.submit_batch(requests)

        # Save metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        metadata_file = Path(output_dir) / f"batch_metadata_{batch_id}.json"

        metadata = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "model": self.model,
            "total_edges": len(edges),
            "edge_ids": [e["edge_id"] for e in edges],
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.success(f"Batch submitted: {batch_id}")
        logger.info(f"Metadata saved to: {metadata_file}")

        return batch_id

    def collect_batch_results(
        self,
        batch_id: str,
        edges: List[Dict[str, Any]],
        output_dir: str = "./data/comparison_batches",
    ) -> List[Dict[str, Any]]:
        """
        Collect and parse Claude classification results.

        Args:
            batch_id: Batch ID to collect results from
            edges: Original edges list (for merging)
            output_dir: Directory containing batch metadata

        Returns:
            List of edges with Claude classifications
        """
        logger.info(f"Collecting results for batch: {batch_id}")

        # Retrieve results from Anthropic API
        batch_results = self.anthropic_client.retrieve_batch_results(batch_id)

        # Parse results
        results_map = {}
        for result in batch_results:
            custom_id = result.get("custom_id")
            if custom_id:
                if result.get("result", {}).get("type") == "succeeded":
                    message = result["result"]["message"]
                    response_text = message["content"][0]["text"]
                    classification = self._parse_classification_response(response_text)
                    results_map[custom_id] = {
                        "classification": classification,
                        "response_raw": response_text,
                    }
                else:
                    error = result.get("result", {}).get("error", {})
                    results_map[custom_id] = {
                        "classification": None,
                        "error": error.get("message", "Unknown error"),
                    }

        # Merge with edges
        merged_results = []
        for edge in edges:
            edge_id = edge["edge_id"]
            custom_id = f"edge_{edge_id}"
            result_data = results_map.get(custom_id, {})

            merged_results.append(
                {
                    **edge,
                    "claude_classification": result_data.get("classification"),
                    "claude_response_raw": result_data.get("response_raw"),
                    "claude_error": result_data.get("error"),
                }
            )

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = Path(output_dir) / f"claude_results_{batch_id}_{timestamp}.json"

        output_data = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "total_edges": len(merged_results),
            "results": merged_results,
        }

        with open(results_file, "w") as f:
            json.dump(output_data, f, indent=2)

        logger.success(f"Results saved to: {results_file}")
        return merged_results

    def _parse_classification_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        """
        Parse Claude's JSON response into structured classification.

        Args:
            response_text: Raw response text from Claude

        Returns:
            Parsed classification dict or None on error
        """
        try:
            # Try to extract JSON from response
            # Claude should return JSON in format: {"relationships": [...]}
            response_text = response_text.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]

            response_text = response_text.strip()

            # Parse JSON
            data = json.loads(response_text)

            # Extract relationship types
            relationships = data.get("relationships", [])
            relationship_types = [r.get("type") for r in relationships if r.get("type")]

            return {
                "relationships": relationships,
                "relationship_types": relationship_types,
                "num_relationships": len(relationships),
            }

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response text: {response_text[:200]}...")
            return None
        except Exception as e:
            logger.error(f"Error parsing classification: {e}")
            return None

