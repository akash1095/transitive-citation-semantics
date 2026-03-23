#!/usr/bin/env python3
"""
Batch Annotation CLI

Extract/annotate semantic relationships from raw citations using Anthropic Claude Sonnet 4.5.

Usage:
    # Submit batch annotation
    python -m citation_semantics.evaluation.annotate_with_claude_batch --submit --sample-size 50

    # Collect results
    python -m citation_semantics.evaluation.annotate_with_claude_batch --collect msgbatch_xxx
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
    """Submit batch annotation."""
    logger.info("=== SUBMITTING BATCH ANNOTATION ===")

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

    # Sample raw citations (without semantic relationships)
    logger.info(f"Sampling {args.sample_size} raw citation edges from graph...")
    edges = evaluator.sample_raw_citations(
        sample_size=args.sample_size,
        min_citation_count=args.min_citation_count,
        head_min_year=args.head_min_year,
        tail_min_year=args.tail_min_year,
    )

    if not edges:
        logger.error("No raw citation edges found matching criteria")
        return

    logger.info(f"Sampled {len(edges)} raw citation edges")

    # Submit batch
    batch_id = evaluator.submit_batch_annotation(
        edges=edges,
        output_dir=args.output_dir,
    )

    logger.success(f"\n{'='*60}")
    logger.success(f"ANNOTATION BATCH SUBMITTED SUCCESSFULLY!")
    logger.success(f"{'='*60}")
    logger.success(f"Batch ID: {batch_id}")
    logger.success(f"Sample Size: {len(edges)} edges")
    logger.success(f"Model: {args.model}")
    logger.success(f"\nTo collect results later, run:")
    logger.success(
        f"  python -m citation_semantics.evaluation.annotate_with_claude_batch --collect {batch_id}"
    )
    logger.success(f"{'='*60}\n")


def collect_batch(args):
    """Collect batch results."""
    logger.info("=== COLLECTING ANNOTATION RESULTS ===")

    # Initialize client
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))

    evaluator = RelationshipEvaluator(
        anthropic_client=anthropic_client,
    )

    # Collect results
    logger.info(f"Collecting results for batch: {args.batch_id}")
    results_data = evaluator.collect_annotation_results(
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
        evaluator.print_annotation_distribution(results)
        logger.success(
            f"Results saved to: {args.output_dir}/annotation_results_{args.batch_id}_*.json"
        )
    else:
        logger.warning("No results to display")


def main():
    """Main CLI entry point."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Batch annotation using Anthropic Claude Sonnet 4.5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Submit batch annotation
  python -m citation_semantics.evaluation.annotate_with_claude_batch --submit --sample-size 50

  # Collect results
  python -m citation_semantics.evaluation.annotate_with_claude_batch --collect msgbatch_xxx
        """,
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--submit", action="store_true", help="Submit batch annotation"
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
        "--min-citation-count",
        type=int,
        default=5,
        help="Minimum citation count (default: 5)",
    )
    parser.add_argument(
        "--head-min-year", type=int, help="Minimum year for citing paper"
    )
    parser.add_argument(
        "--tail-min-year", type=int, help="Minimum year for cited paper"
    )
    parser.add_argument(
        "--model", default="claude-sonnet-4-20250514", help="Claude model to use"
    )

    # Common options
    parser.add_argument(
        "--output-dir", default="./data/annotation_batches", help="Output directory"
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


# poetry run python -m citation_semantics.evaluation.annotate_with_claude_batch --submit --sample-size 50
# python -m citation_semantics.evaluation.annotate_with_claude_batch --collect msgbatch_01TPhoNsYpBj9R2XzvxrKjfc

# msgbatch_016yT1tsSAFWLiUcVwMxcnbt
