"""
Evaluation Framework

Evaluates relationship extraction quality using Claude Sonnet 4.5 with batch processing.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter
from loguru import logger


class RelationshipEvaluator:
    """Evaluates extracted relationships using a larger LLM with batch processing."""

    def __init__(
        self,
        anthropic_client=None,
        neo4j_client=None,
        model: str = "claude-sonnet-4-20250514",
        config=None,
    ):
        """
        Initialize relationship evaluator.

        Args:
            anthropic_client: Anthropic API client
            neo4j_client: Neo4j client for graph access
            model: Model name for evaluation
            config: Configuration object
        """
        self.anthropic_client = anthropic_client
        self.neo4j_client = neo4j_client
        self.model = model
        self.config = config

        logger.info(f"Relationship evaluator initialized with model: {model}")

    def evaluate_relationship(
        self,
        relationship: Dict[str, Any],
        paper_a: Dict[str, Any],
        paper_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Evaluate a single relationship extraction.

        Args:
            relationship: Extracted relationship
            paper_a: First paper metadata
            paper_b: Second paper metadata

        Returns:
            Evaluation results with scores and feedback
        """
        # Placeholder implementation
        logger.debug(f"Evaluating relationship: {relationship.get('type')}")

        return {
            "relationship_id": f"{relationship.get('from_paper')}_{relationship.get('to_paper')}",
            "extracted_type": relationship.get("type"),
            "is_correct": True,
            "confidence_score": 0.9,
            "feedback": "Placeholder evaluation",
            "suggested_type": relationship.get("type"),
        }

    def evaluate_batch(
        self, relationships: List[Dict[str, Any]], papers: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Evaluate multiple relationships in batch.

        Args:
            relationships: List of extracted relationships
            papers: Dictionary of paper metadata by paper_id

        Returns:
            List of evaluation results
        """
        # Placeholder implementation
        logger.info(f"Batch evaluating {len(relationships)} relationships")
        return []

    def calculate_metrics(self, evaluations: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate evaluation metrics.

        Args:
            evaluations: List of evaluation results

        Returns:
            Dictionary of metrics (accuracy, precision, recall, etc.)
        """
        # Placeholder implementation
        logger.info("Calculating evaluation metrics")

        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "total_evaluated": len(evaluations),
        }

    def generate_report(
        self, evaluations: List[Dict[str, Any]], output_path: Optional[str] = None
    ) -> str:
        """
        Generate evaluation report.

        Args:
            evaluations: List of evaluation results
            output_path: Optional path to save report

        Returns:
            Report text
        """
        # Placeholder implementation
        logger.info("Generating evaluation report")
        return "Placeholder report"

    def sample_edges_from_graph(
        self, sample_size: int = 50, min_confidence: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Sample random citation edges from Neo4j graph for evaluation.

        Args:
            sample_size: Number of edges to sample
            min_confidence: Minimum confidence level ('high', 'medium', 'low')

        Returns:
            List of edge dictionaries with paper and relationship info
        """
        if not self.neo4j_client:
            raise RuntimeError("Neo4j client not initialized")

        logger.info(f"Sampling {sample_size} edges from graph...")

        # Build query to sample edges with semantic relationships
        query = """
        MATCH (citing:Paper)-[r]->(cited:Paper)
        WHERE citing.abstract IS NOT NULL
          AND cited.abstract IS NOT NULL
          AND type(r) IN [
              'BUILDS_UPON', 'ORIGINATES', 'ADVANCES',
              'TRANSFERS', 'BENCHMARKS', 'INVESTIGATES'
          ]
        """

        if min_confidence:
            query += f"\n  AND r.confidence = '{min_confidence}'"

        query += """
        WITH citing, cited,
             collect(type(r)) AS semantic_types,
             collect({
                 type: type(r),
                 confidence: r.confidence,
                 evidence: r.evidence,
                 explanation: r.explanation
             }) AS relationship_details,
             rand() AS random
        ORDER BY random
        LIMIT $limit
        RETURN
            citing.paper_id AS citing_paper_id,
            citing.title AS citing_title,
            citing.abstract AS citing_abstract,
            citing.year AS citing_year,
            citing.layer AS citing_layer,
            cited.paper_id AS cited_paper_id,
            cited.title AS cited_title,
            cited.abstract AS cited_abstract,
            cited.year AS cited_year,
            cited.layer AS cited_layer,
            semantic_types,
            relationship_details
        """

        results = self.neo4j_client.execute_query(query, {"limit": sample_size})

        # Add edge_id to each result
        edges = []
        for i, record in enumerate(results):
            edge = dict(record)
            edge["edge_id"] = i
            edges.append(edge)

        logger.info(f"Sampled {len(edges)} edges")
        return edges

    def create_evaluation_prompt(
        self,
        citing_title: str,
        citing_abstract: str,
        cited_title: str,
        cited_abstract: str,
        system_predicted_types: List[str],
    ) -> str:
        """
        Generate evaluation prompt for Claude using the 6-type taxonomy.

        Args:
            citing_title: Title of citing paper
            citing_abstract: Abstract of citing paper
            cited_title: Title of cited paper
            cited_abstract: Abstract of cited paper
            system_predicted_types: List of system-predicted relationship types

        Returns:
            Formatted evaluation prompt
        """
        prompt = f"""You are an expert scientific literature analyst evaluating semantic relationships between research papers.

**Your Task:** Evaluate whether the system-predicted relationships are reasonable using LENIENT criteria.

---

**CITING PAPER:**
Title: {citing_title}
Abstract: {citing_abstract}

**CITED PAPER:**
Title: {cited_title}
Abstract: {cited_abstract}

**RELATIONSHIP TAXONOMY (6 Types):**

**Backward Relationships** (citing paper references older work):
1. **Builds-Upon**: Citing paper adopts, extends, or implements methodological components from cited work
2. **Originates**: Citing paper addresses a problem, gap, or limitation identified in cited work
3. **Investigates**: Citing paper analyzes properties, behaviors, or limitations of cited work

**Forward Relationships** (citing paper builds on seed/newer work):
4. **Advances**: Citing paper refines/modifies cited methodology within same domain
5. **Transfers**: Citing paper applies cited methodology to different domain/modality
6. **Benchmarks**: Citing paper conducts empirical performance comparison with quantitative metrics
7. **Investigates**: Systematic analytical investigation (bidirectional)

**SYSTEM PREDICTION:**
The automated system identified: {', '.join(system_predicted_types) if system_predicted_types else 'No relationships'}

**EVALUATION CRITERIA (LENIENT):**
- If AT LEAST ONE predicted relationship is reasonable/plausible, consider it a MATCH
- Accept semantically similar relationships
- Accept relationships partially supported by abstracts
- Only mark as "disagree" if ALL predicted relationships are clearly wrong
- Consider limitations of abstract-only analysis

**OUTPUT FORMAT:**
Provide your evaluation as valid JSON only:

{{
  "relationships": [
    {{
      "type": "Builds-Upon|Originates|Advances|Transfers|Benchmarks|Investigates",
      "evidence": "Specific text from abstracts (max 30 words)",
      "confidence": "high|low",
      "justification": "Why this relationship exists (max 30 words)"
    }}
  ],
  "no_relationship_reason": "Only if no relationships found, explain why",
  "agreement_with_system": "agree|partial|disagree",
  "notes": "Any additional observations"
}}

**AGREEMENT CRITERIA:**
- "agree" = All or most system predictions are valid
- "partial" = At least one system prediction is valid
- "disagree" = None of the system predictions are valid

**CRITICAL:** Output ONLY the JSON object. No preamble, no explanation outside JSON."""

        return prompt

    def submit_batch_evaluation(
        self, edges: List[Dict[str, Any]], output_dir: str = "./data/evaluation_batches"
    ) -> str:
        """
        Submit batch evaluation to Anthropic API.

        Args:
            edges: List of sampled edges from graph
            output_dir: Directory to save batch metadata

        Returns:
            Batch ID for tracking
        """
        if not self.anthropic_client:
            raise RuntimeError("Anthropic client not initialized")

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Create batch requests
        requests = []
        for edge in edges:
            prompt = self.create_evaluation_prompt(
                citing_title=edge["citing_title"],
                citing_abstract=edge["citing_abstract"],
                cited_title=edge["cited_title"],
                cited_abstract=edge["cited_abstract"],
                system_predicted_types=edge.get("semantic_types", []),
            )

            request = {
                "custom_id": f"edge_{edge['edge_id']}",
                "params": {
                    "model": self.model,
                    "max_tokens": 1024,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
            requests.append(request)

        # Save batch metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Submit batch
        batch_id = self.anthropic_client.submit_batch(requests)

        # Save metadata with edges for later retrieval
        metadata = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "num_requests": len(requests),
            "edges": edges,
            "model": self.model,
        }

        metadata_file = Path(output_dir) / f"batch_metadata_{batch_id}.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Batch submitted: {batch_id}")
        logger.info(f"Metadata saved to: {metadata_file}")

        return batch_id

    def collect_batch_results(
        self, batch_id: str, output_dir: str = "./data/evaluation_batches"
    ) -> Dict[str, Any]:
        """
        Collect results from a completed batch.

        Args:
            batch_id: Batch ID to collect results from
            output_dir: Directory containing batch metadata

        Returns:
            Dictionary with merged results and statistics
        """
        if not self.anthropic_client:
            raise RuntimeError("Anthropic client not initialized")

        # Load metadata
        metadata_file = Path(output_dir) / f"batch_metadata_{batch_id}.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

        logger.info(f"Loading metadata from {metadata_file}...")
        with open(metadata_file, "r") as f:
            metadata = json.load(f)

        edges = metadata["edges"]
        logger.info(f"Loaded {len(edges)} edges from metadata")

        # Check batch status
        logger.info(f"Checking batch status for {batch_id}...")
        status = self.anthropic_client.get_batch_status(batch_id)

        logger.info(f"Batch status: {status['status']}")
        logger.info(
            f"Requests: {status['request_counts']['succeeded']} succeeded, "
            f"{status['request_counts']['errored']} errored"
        )

        if status["status"] != "ended":
            logger.warning(f"Batch not complete yet (status: {status['status']})")
            logger.info("You can wait for completion or check back later")
            return {"status": status["status"], "batch_id": batch_id}

        # Retrieve results
        logger.info("Retrieving batch results...")
        batch_results = self.anthropic_client.retrieve_batch_results(batch_id)

        # Parse and merge results
        results_map = {}
        for result in batch_results:
            custom_id = result.get("custom_id")
            if custom_id:
                if result.get("result", {}).get("type") == "succeeded":
                    message = result["result"]["message"]
                    response_text = message["content"][0]["text"]
                    evaluation = self._parse_evaluation_response(response_text)
                    results_map[custom_id] = {
                        "evaluation": evaluation,
                        "response_raw": response_text,
                    }
                else:
                    error = result.get("result", {}).get("error", {})
                    results_map[custom_id] = {
                        "evaluation": None,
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
                    "claude_evaluation": result_data.get("evaluation"),
                    "claude_response_raw": result_data.get("response_raw"),
                    "error": result_data.get("error"),
                }
            )

        # Save merged results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = Path(output_dir) / f"batch_results_{batch_id}_{timestamp}.json"

        output_data = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "total_edges": len(merged_results),
            "results": merged_results,
        }

        with open(results_file, "w") as f:
            json.dump(output_data, f, indent=2)

        logger.info(f"Results saved to: {results_file}")

        return output_data

    def _parse_evaluation_response(self, response_text: str) -> Dict[str, Any]:
        """Parse Claude's evaluation response (JSON)."""
        import re

        # Try to extract JSON from response
        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)

        if json_match:
            json_str = json_match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                logger.warning(f"JSON decode error: {e}")
                return {"error": "Failed to parse JSON", "raw_response": response_text}

        return {"error": "No JSON found in response", "raw_response": response_text}

    def print_relationship_distribution(self, results: List[Dict[str, Any]]) -> None:
        """
        Print relationship distribution summary from evaluation results.

        Args:
            results: List of evaluation results
        """
        total_edges = len(results)
        edges_with_relationships = 0
        edges_without_relationships = 0

        # Count relationship types
        relationship_counts = Counter()
        agreement_counts = Counter()

        for result in results:
            claude_eval = result.get("claude_evaluation", {})

            if claude_eval and not claude_eval.get("error"):
                relationships = claude_eval.get("relationships", [])

                if relationships:
                    edges_with_relationships += 1
                    for rel in relationships:
                        relationship_counts[rel["type"]] += 1
                else:
                    edges_without_relationships += 1

                # Count agreement
                agreement = claude_eval.get("agreement_with_system", "")
                if agreement:
                    agreement_counts[agreement] += 1
            else:
                edges_without_relationships += 1

        # Print summary
        print("\n" + "=" * 60)
        print("RELATIONSHIP DISTRIBUTION SUMMARY")
        print("=" * 60)
        print(f"\nTotal Edges Evaluated: {total_edges}")
        print(
            f"Edges with Relationships: {edges_with_relationships} ({edges_with_relationships/total_edges*100:.1f}%)"
        )
        print(
            f"Edges without Relationships: {edges_without_relationships} ({edges_without_relationships/total_edges*100:.1f}%)"
        )

        if relationship_counts:
            print("\n" + "-" * 60)
            print("By Relationship Type:")
            print("-" * 60)
            for rel_type, count in relationship_counts.most_common():
                percentage = count / total_edges * 100
                print(f"  {rel_type:20s}: {count:3d} ({percentage:5.1f}%)")

        if agreement_counts:
            print("\n" + "-" * 60)
            print("Agreement with System:")
            print("-" * 60)
            for agreement, count in agreement_counts.most_common():
                percentage = count / total_edges * 100
                print(
                    f"  {agreement.capitalize():20s}: {count:3d} ({percentage:5.1f}%)"
                )

        print("\n" + "=" * 60 + "\n")

    # ========================================================================
    # ANNOTATION METHODS (for extracting relationships from raw citations)
    # ========================================================================

    def sample_raw_citations(
        self,
        sample_size: int = 50,
        min_citation_count: int = 5,
        head_min_year: Optional[int] = None,
        tail_min_year: Optional[int] = None,
        stratified: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Sample random citation edges WITHOUT semantic relationships for annotation.

        Uses stratified sampling to ensure equal distribution of forward and backward citations.

        Args:
            sample_size: Total number of edges to sample
            min_citation_count: Minimum citation count for papers
            head_min_year: Minimum year for citing paper
            tail_min_year: Minimum year for cited paper
            stratified: If True, split sample_size equally between forward and backward

        Returns:
            List of edge dictionaries with paper info (no semantic relationships)
        """
        if not self.neo4j_client:
            raise RuntimeError("Neo4j client not initialized")

        logger.info(f"Sampling {sample_size} raw citation edges from graph...")

        if not stratified:
            # Simple random sampling (old behavior)
            edges = self.neo4j_client.get_unprocessed_citation_pairs(
                limit=sample_size,
                min_citation_count=min_citation_count,
                head_min_year=head_min_year,
                tail_min_year=tail_min_year,
            )
        else:
            # Stratified sampling: split equally between forward and backward
            backward_size = sample_size // 2
            forward_size = sample_size - backward_size  # Handle odd numbers

            logger.info(
                f"Stratified sampling: {backward_size} backward + {forward_size} forward"
            )

            # Sample backward citations (cited_layer < 0)
            backward_query = """
            MATCH (citing:Paper)-[cites:CITES]->(cited:Paper)
            WHERE citing.abstract IS NOT NULL
              AND cited.abstract IS NOT NULL
              AND cited.layer IS NOT NULL
              AND cited.layer < 0
              AND (citing.citation_count >= $min_citation_count
                   OR cited.citation_count >= $min_citation_count)
            """

            if head_min_year is not None:
                backward_query += "\n  AND citing.year >= $head_min_year"
            if tail_min_year is not None:
                backward_query += "\n  AND cited.year >= $tail_min_year"

            backward_query += """
              AND NOT EXISTS {
                  MATCH (citing)-[r]-(cited)
                  WHERE type(r) IN [
                    'BUILDS_UPON', 'ORIGINATES', 'ADVANCES',
                    'TRANSFERS', 'BENCHMARKS', 'INVESTIGATES'
                  ]
              }

            RETURN citing.paper_id AS citing_id,
                   citing.title AS citing_title,
                   citing.abstract AS citing_abstract,
                   citing.layer AS citing_layer,
                   cited.paper_id AS cited_id,
                   cited.title AS cited_title,
                   cited.abstract AS cited_abstract,
                   cited.layer AS cited_layer,
                   cites.contexts AS citation_contexts,
                   cites.intents AS citation_intents,
                   cites.is_influential AS is_influential
            ORDER BY rand()
            LIMIT $limit
            """

            params = {"min_citation_count": min_citation_count, "limit": backward_size}
            if head_min_year is not None:
                params["head_min_year"] = head_min_year
            if tail_min_year is not None:
                params["tail_min_year"] = tail_min_year

            backward_edges = self.neo4j_client.execute_query(backward_query, params)
            logger.info(f"Sampled {len(backward_edges)} backward citations")

            # Sample forward citations (cited_layer >= 0 AND citing_layer > cited_layer)
            forward_query = """
            MATCH (citing:Paper)-[cites:CITES]->(cited:Paper)
            WHERE citing.abstract IS NOT NULL
              AND cited.abstract IS NOT NULL
              AND citing.layer IS NOT NULL
              AND cited.layer IS NOT NULL
              AND cited.layer >= 0
              AND citing.layer > cited.layer
              AND (citing.citation_count >= $min_citation_count
                   OR cited.citation_count >= $min_citation_count)
            """

            if head_min_year is not None:
                forward_query += "\n  AND citing.year >= $head_min_year"
            if tail_min_year is not None:
                forward_query += "\n  AND cited.year >= $tail_min_year"

            forward_query += """
              AND NOT EXISTS {
                  MATCH (citing)-[r]-(cited)
                  WHERE type(r) IN [
                    'BUILDS_UPON', 'ORIGINATES', 'ADVANCES',
                    'TRANSFERS', 'BENCHMARKS', 'INVESTIGATES'
                  ]
              }

            RETURN citing.paper_id AS citing_id,
                   citing.title AS citing_title,
                   citing.abstract AS citing_abstract,
                   citing.layer AS citing_layer,
                   cited.paper_id AS cited_id,
                   cited.title AS cited_title,
                   cited.abstract AS cited_abstract,
                   cited.layer AS cited_layer,
                   cites.contexts AS citation_contexts,
                   cites.intents AS citation_intents,
                   cites.is_influential AS is_influential
            ORDER BY rand()
            LIMIT $limit
            """

            params = {"min_citation_count": min_citation_count, "limit": forward_size}
            if head_min_year is not None:
                params["head_min_year"] = head_min_year
            if tail_min_year is not None:
                params["tail_min_year"] = tail_min_year

            forward_edges = self.neo4j_client.execute_query(forward_query, params)
            logger.info(f"Sampled {len(forward_edges)} forward citations")

            # Combine both samples
            edges = backward_edges + forward_edges

        # Add edge_id to each result
        for i, edge in enumerate(edges):
            edge["edge_id"] = i

        logger.info(f"Total sampled: {len(edges)} raw citation edges")
        return edges

    def create_annotation_prompt(
        self,
        citing_title: str,
        citing_abstract: str,
        cited_title: str,
        cited_abstract: str,
        citing_layer: Optional[int] = None,
        cited_layer: Optional[int] = None,
        citation_contexts: Optional[List[str]] = None,
        citation_intents: Optional[List[str]] = None,
    ) -> str:
        """
        Generate annotation prompt for Claude to extract relationships.
        Uses direction-aware prompts (backward vs forward) from prompts.py.

        Args:
            citing_title: Title of citing paper
            citing_abstract: Abstract of citing paper
            cited_title: Title of cited paper
            cited_abstract: Abstract of cited paper
            citing_layer: Layer of citing paper (used to determine direction)
            cited_layer: Layer of cited paper (used to determine direction)
            citation_contexts: Optional citation context snippets
            citation_intents: Optional citation intents

        Returns:
            Formatted annotation prompt (backward or forward)
        """
        from citation_semantics.relationship.prompts import (
            BACKWARD_PROMPT_WITH_CONTEXT,
            FORWARD_PROMPT_WITH_CONTEXT,
        )

        # Determine direction based on layers
        # Layer semantics:
        #   L0 = seed paper
        #   L-1, L-2 = papers cited BY seed (backward layers)
        #   L+1, L+2 = papers that CITE seed (forward layers)
        #
        # Backward relationships (L-2→L-1, L-1→L0):
        #   - Cited paper is in negative layer (L-1, L-2)
        #   - Example: Transformer (L0) cites Attention (L-1) → Builds-Upon
        #
        # Forward relationships (L0→L+1, L+1→L+2):
        #   - Cited paper is L0 or positive, AND citing paper is in higher positive layer
        #   - Example: BERT (L+1) cites Transformer (L0) → Advances
        #
        direction = "backward"  # default
        if citing_layer is not None and cited_layer is not None:
            if cited_layer < 0:
                # Cited paper is in backward layer (L-1, L-2) → backward relationship
                # Example: citing_layer=0, cited_layer=-1 → backward (L-1→L0)
                direction = "backward"
            elif cited_layer >= 0 and citing_layer > cited_layer:
                # Cited paper is seed or forward layer, citing paper is higher → forward relationship
                # Example: citing_layer=1, cited_layer=0 → forward (L0→L+1)
                direction = "forward"
            # If same layer or other cases, default to backward

        # Format citation context and intent
        context_text = (
            "\n".join(f"- {ctx}" for ctx in citation_contexts if ctx)
            if citation_contexts
            else "Not available"
        )
        intent_text = (
            ", ".join(citation_intents) if citation_intents else "Not specified"
        )

        # Use the appropriate prompt template with context
        if direction == "backward":
            prompt = BACKWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
                citation_intent=intent_text,
            )
        else:  # forward
            prompt = FORWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
                citation_intent=intent_text,
            )

        return prompt

    def submit_batch_annotation(
        self, edges: List[Dict[str, Any]], output_dir: str = "./data/annotation_batches"
    ) -> str:
        """
        Submit batch annotation to Anthropic API.

        Args:
            edges: List of sampled raw citation edges
            output_dir: Directory to save batch metadata

        Returns:
            Batch ID for tracking
        """
        if not self.anthropic_client:
            raise RuntimeError("Anthropic client not initialized")

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Create batch requests
        requests = []
        for edge in edges:
            prompt = self.create_annotation_prompt(
                citing_title=edge["citing_title"],
                citing_abstract=edge["citing_abstract"],
                cited_title=edge["cited_title"],
                cited_abstract=edge["cited_abstract"],
                citing_layer=edge.get("citing_layer"),
                cited_layer=edge.get("cited_layer"),
                citation_contexts=edge.get("citation_contexts"),
                citation_intents=edge.get("citation_intents"),
            )

            request = {
                "custom_id": f"edge_{edge['edge_id']}",
                "params": {
                    "model": self.model,
                    "max_tokens": 1024,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
            requests.append(request)

        # Save batch metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Submit batch
        batch_id = self.anthropic_client.submit_batch(requests)

        # Save metadata with edges for later retrieval
        metadata = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "num_requests": len(requests),
            "edges": edges,
            "model": self.model,
            "workflow": "annotation",
        }

        metadata_file = Path(output_dir) / f"annotation_metadata_{batch_id}.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Annotation batch submitted: {batch_id}")
        logger.info(f"Metadata saved to: {metadata_file}")

        return batch_id

    def collect_annotation_results(
        self, batch_id: str, output_dir: str = "./data/annotation_batches"
    ) -> Dict[str, Any]:
        """
        Collect results from a completed annotation batch.

        Args:
            batch_id: Batch ID to collect results from
            output_dir: Directory containing batch metadata

        Returns:
            Dictionary with merged results and statistics
        """
        if not self.anthropic_client:
            raise RuntimeError("Anthropic client not initialized")

        # Load metadata
        metadata_file = Path(output_dir) / f"annotation_metadata_{batch_id}.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

        logger.info(f"Loading metadata from {metadata_file}...")
        with open(metadata_file, "r") as f:
            metadata = json.load(f)

        edges = metadata["edges"]
        logger.info(f"Loaded {len(edges)} edges from metadata")

        # Check batch status
        logger.info(f"Checking batch status for {batch_id}...")
        status = self.anthropic_client.get_batch_status(batch_id)

        logger.info(f"Batch status: {status['status']}")
        logger.info(
            f"Requests: {status['request_counts']['succeeded']} succeeded, "
            f"{status['request_counts']['errored']} errored"
        )

        if status["status"] != "ended":
            logger.warning(f"Batch not complete yet (status: {status['status']})")
            logger.info("You can wait for completion or check back later")
            return {"status": status["status"], "batch_id": batch_id}

        # Retrieve results
        logger.info("Retrieving batch results...")
        batch_results = self.anthropic_client.retrieve_batch_results(batch_id)

        # Parse and merge results
        results_map = {}
        for result in batch_results:
            custom_id = result.get("custom_id")
            if custom_id:
                if result.get("result", {}).get("type") == "succeeded":
                    message = result["result"]["message"]
                    response_text = message["content"][0]["text"]
                    annotation = self._parse_evaluation_response(response_text)
                    results_map[custom_id] = {
                        "annotation": annotation,
                        "response_raw": response_text,
                    }
                else:
                    error = result.get("result", {}).get("error", {})
                    results_map[custom_id] = {
                        "annotation": None,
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
                    "claude_annotation": result_data.get("annotation"),
                    "claude_response_raw": result_data.get("response_raw"),
                    "error": result_data.get("error"),
                }
            )

        # Save merged results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = (
            Path(output_dir) / f"annotation_results_{batch_id}_{timestamp}.json"
        )

        output_data = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "total_edges": len(merged_results),
            "results": merged_results,
        }

        with open(results_file, "w") as f:
            json.dump(output_data, f, indent=2)

        logger.info(f"Results saved to: {results_file}")

        return output_data

    def print_annotation_distribution(self, results: List[Dict[str, Any]]) -> None:
        """
        Print annotation distribution summary from annotation results.

        Args:
            results: List of annotation results
        """
        total_edges = len(results)
        edges_with_relationships = 0
        edges_without_relationships = 0

        # Count relationship types
        relationship_counts = Counter()

        for result in results:
            claude_annot = result.get("claude_annotation", {})

            if claude_annot and not claude_annot.get("error"):
                relationships = claude_annot.get("relationships", [])

                if relationships:
                    edges_with_relationships += 1
                    for rel in relationships:
                        relationship_counts[rel["type"]] += 1
                else:
                    edges_without_relationships += 1
            else:
                edges_without_relationships += 1

        # Print summary
        print("\n" + "=" * 60)
        print("ANNOTATION DISTRIBUTION SUMMARY")
        print("=" * 60)
        print(f"\nTotal Edges Annotated: {total_edges}")
        print(
            f"Edges with Relationships: {edges_with_relationships} ({edges_with_relationships/total_edges*100:.1f}%)"
        )
        print(
            f"Edges without Relationships: {edges_without_relationships} ({edges_without_relationships/total_edges*100:.1f}%)"
        )

        if relationship_counts:
            print("\n" + "-" * 60)
            print("By Relationship Type:")
            print("-" * 60)
            for rel_type, count in relationship_counts.most_common():
                percentage = count / total_edges * 100
                print(f"  {rel_type:20s}: {count:3d} ({percentage:5.1f}%)")

        print("\n" + "=" * 60 + "\n")
