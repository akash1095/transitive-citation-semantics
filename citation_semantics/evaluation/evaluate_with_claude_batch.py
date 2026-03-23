#!/usr/bin/env python3
"""
Batch Evaluation CLI

Submit and collect batch evaluations using Anthropic Claude Sonnet 4.5.

Usage:
    # Submit batch evaluation
    python -m citation_semantics.evaluation.evaluate_with_claude_batch --submit --sample-size 50

    # Collect results
    python -m citation_semantics.evaluation.evaluate_with_claude_batch --collect msgbatch_xxx
"""

import argparse
import os
import sys
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

from citation_semantics.evaluation.anthropic_client import AnthropicClient
from citation_semantics.evaluation.evaluator import RelationshipEvaluator
from citation_semantics.knowledge_graph import Neo4jClient


def setup_logging(verbose: bool = False):
    """Configure logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def submit_batch(args):
    """Submit batch evaluation."""
    logger.info("=== SUBMITTING BATCH EVALUATION ===")

    # Initialize clients
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))
    neo4j_client = Neo4jClient(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        user=os.getenv("NEO4J_USER", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", ""),
    )

    evaluator = RelationshipEvaluator(
        anthropic_client=anthropic_client,
        neo4j_client=neo4j_client,
        model=args.model,
    )

    # Sample edges
    logger.info(f"Sampling {args.sample_size} edges from graph...")
    edges = evaluator.sample_edges_from_graph(
        sample_size=args.sample_size,
        min_confidence=args.min_confidence,
    )

    if not edges:
        logger.error("No edges found matching criteria")
        return

    logger.info(f"Sampled {len(edges)} edges")

    # Submit batch
    batch_id = evaluator.submit_batch_evaluation(
        edges=edges,
        output_dir=args.output_dir,
    )

    logger.success(f"\n{'='*60}")
    logger.success(f"BATCH SUBMITTED SUCCESSFULLY!")
    logger.success(f"{'='*60}")
    logger.success(f"Batch ID: {batch_id}")
    logger.success(f"Sample Size: {len(edges)} edges")
    logger.success(f"Model: {args.model}")
    logger.success(f"\nTo collect results later, run:")
    logger.success(
        f"  python -m citation_semantics.evaluation.evaluate_with_claude_batch --collect {batch_id}"
    )
    logger.success(f"{'='*60}\n")


def collect_batch(args):
    """Collect batch results."""
    logger.info("=== COLLECTING BATCH RESULTS ===")

    # Initialize client
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))

    evaluator = RelationshipEvaluator(
        anthropic_client=anthropic_client,
    )

    # Collect results
    logger.info(f"Collecting results for batch: {args.batch_id}")
    results_data = evaluator.collect_batch_results(
        batch_id=args.batch_id,
        output_dir=args.output_dir,
    )

    # Check if batch is complete
    if results_data.get("status") != "ended" and "results" not in results_data:
        logger.warning(f"Batch not complete yet (status: {results_data.get('status')})")
        return

    # Print distribution summary
    results = results_data.get("results", [])
    if results:
        evaluator.print_relationship_distribution(results)
        logger.success(
            f"Results saved to: {args.output_dir}/batch_results_{args.batch_id}_*.json"
        )
    else:
        logger.warning("No results to display")


def main():
    """Main CLI entry point."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Batch evaluation using Anthropic Claude Sonnet 4.5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Submit batch evaluation
  python -m citation_semantics.evaluation.evaluate_with_claude_batch --submit --sample-size 50

  # Collect results
  python -m citation_semantics.evaluation.evaluate_with_claude_batch --collect msgbatch_xxx
        """,
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--submit", action="store_true", help="Submit batch evaluation"
    )
    mode_group.add_argument(
        "--collect", metavar="BATCH_ID", help="Collect batch results"
    )

    # Submit options
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Number of edges to sample (default: 50)",
    )
    parser.add_argument(
        "--min-confidence",
        choices=["high", "medium", "low"],
        help="Minimum confidence level",
    )
    parser.add_argument(
        "--model", default="claude-sonnet-4-20250514", help="Claude model to use"
    )

    # Common options
    parser.add_argument(
        "--output-dir", default="./data/evaluation_batches", help="Output directory"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    setup_logging(args.verbose)

    try:
        if args.submit:
            submit_batch(args)
        elif args.collect:
            args.batch_id = args.collect
            collect_batch(args)
    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        if args.verbose:
            logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()
