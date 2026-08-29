"""
Compare Qwen3 vs Claude Classifications

Simplified pipeline that:
1. Samples 200 edges per seed (400 total) stratified by direction
2. Submits separate batch requests per seed for easier tracking
3. Collects results and computes metrics

Usage:
    # Sample and submit (creates separate batches per seed)
    python scripts/compare_qwen3_vs_claude.py --sample --submit --confidence high

    # Check status
    python scripts/compare_qwen3_vs_claude.py --status

    # Collect results (auto-detects batch IDs from metadata)
    python scripts/compare_qwen3_vs_claude.py --collect

    # Recalculate metrics from existing results (no API calls)
    python scripts/compare_qwen3_vs_claude.py --recalculate-metrics
"""

import os
import sys
import json
import argparse
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

load_dotenv()
# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from citation_semantics.evaluation.stratified_sampler import StratifiedSampler
from citation_semantics.evaluation.claude_classifier import ClaudeClassifier
from citation_semantics.evaluation.model_comparator import ModelComparator
from citation_semantics.evaluation.anthropic_client import AnthropicClient


def sample_and_submit(args):
    """Sample edges and submit separate batch requests per seed."""
    logger.info("=" * 80)
    logger.info("STEP 1: STRATIFIED SAMPLING & CLAUDE SUBMISSION")
    logger.info("=" * 80)

    # Configure Neo4j connections for both seeds
    neo4j_configs = [
        {
            "uri": "bolt://localhost:7687",
            "user": os.getenv("NEO4J_USER", "neo4j"),
            "password": os.getenv("NEO4J_PASSWORD", "your_password"),
            "database": "neo4j",
            "seed_name": "deberta",
        },
        {
            "uri": "bolt://localhost:7688",
            "user": os.getenv("NEO4J_USER_VIT", "neo4j"),
            "password": os.getenv("NEO4J_PASSWORD_VIT", "your_password"),
            "database": "neo4j",
            "seed_name": "vit",
        },
    ]

    # Initialize sampler
    logger.info("\n📊 Initializing stratified sampler...")
    sampler = StratifiedSampler(neo4j_configs)

    # Perform stratified sampling
    logger.info(f"\n🎯 Sampling {args.total_per_seed} edges per seed...")

    # Convert "all" to None for no filtering
    confidence_filter = None if args.confidence == "all" else args.confidence
    logger.info(f"   Confidence filter: {confidence_filter if confidence_filter else 'None (all)'}")

    edges = sampler.stratified_sample(
        total_per_seed=args.total_per_seed,
        confidence_filter=confidence_filter,
    )

    # Close connections
    sampler.close_all()

    # Save sampled edges
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_file = output_dir / "stratified_sample.json"
    with open(sample_file, "w") as f:
        json.dump(edges, f, indent=2)
    logger.success(f"\n💾 Saved {len(edges)} sampled edges to: {sample_file}")

    if args.submit:
        # Group edges by seed
        edges_by_seed = {}
        for edge in edges:
            seed_name = edge.get("seed_name", "unknown")
            if seed_name not in edges_by_seed:
                edges_by_seed[seed_name] = []
            edges_by_seed[seed_name].append(edge)

        # Initialize Claude classifier
        logger.info("\n🤖 Initializing Claude classifier...")
        anthropic_client = AnthropicClient(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            model=args.model,
        )
        classifier = ClaudeClassifier(anthropic_client, model=args.model)

        # Submit separate batch per seed
        batch_metadata = {}

        for seed_name, seed_edges in edges_by_seed.items():
            logger.info(f"\n📤 Submitting batch for {seed_name} ({len(seed_edges)} edges)...")

            batch_id = classifier.submit_batch_classification(
                edges=seed_edges,
                output_dir=str(output_dir),
                # batch_description=f"Qwen3 vs Claude comparison - {seed_name}",
            )

            batch_metadata[seed_name] = {
                "batch_id": batch_id,
                "count": len(seed_edges),
                "model": args.model,
            }

            logger.success(f"✅ {seed_name}: {batch_id}")

        # Save batch metadata
        metadata_file = output_dir / "batch_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(batch_metadata, f, indent=2)

        logger.success("\n" + "=" * 80)
        logger.success("✅ ALL BATCHES SUBMITTED SUCCESSFULLY!")
        logger.success("=" * 80)
        for seed_name, meta in batch_metadata.items():
            logger.success(f"{seed_name}:")
            logger.success(f"  Batch ID: {meta['batch_id']}")
            logger.success(f"  Edges:    {meta['count']}")
        logger.success(f"\nMetadata saved to: {metadata_file}")
        logger.success(f"\nTo collect results later, run:")
        logger.success(f"  python scripts/compare_qwen3_vs_claude.py --collect")
        logger.success("=" * 80 + "\n")


def check_status(args):
    """Check batch status for all seeds."""
    output_dir = Path(args.output_dir)
    metadata_file = output_dir / "batch_metadata.json"

    if not metadata_file.exists():
        logger.error(f"Batch metadata not found: {metadata_file}")
        logger.error("Please run with --sample --submit first")
        return

    with open(metadata_file, "r") as f:
        batch_metadata = json.load(f)

    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))

    print("\n" + "=" * 80)
    print("BATCH STATUS")
    print("=" * 80)

    for seed_name, meta in batch_metadata.items():
        batch_id = meta["batch_id"]
        status = anthropic_client.get_batch_status(batch_id)

        print(f"\n{seed_name.upper()}:")
        print(f"  Batch ID:     {status['id']}")
        print(f"  Status:       {status['status']}")
        print(f"  Processing:   {status['request_counts']['processing']}")
        print(f"  Succeeded:    {status['request_counts']['succeeded']}")
        print(f"  Errored:      {status['request_counts']['errored']}")
        print(f"  Created:      {status['created_at']}")
        print(f"  Expires:      {status['expires_at']}")

    print("=" * 80 + "\n")


def collect_and_compare(args):
    """Collect Claude results and compare with Qwen3."""
    logger.info("=" * 80)
    logger.info("STEP 2: COLLECT RESULTS & COMPUTE METRICS")
    logger.info("=" * 80)

    output_dir = Path(args.output_dir)

    # Load batch metadata
    metadata_file = output_dir / "batch_metadata.json"
    if not metadata_file.exists():
        logger.error(f"Batch metadata not found: {metadata_file}")
        logger.error("Please run with --sample --submit first")
        return

    with open(metadata_file, "r") as f:
        batch_metadata = json.load(f)

    # Load sampled edges
    sample_file = output_dir / "stratified_sample.json"
    if not sample_file.exists():
        logger.error(f"Sample file not found: {sample_file}")
        return

    logger.info(f"\n📂 Loading sampled edges from: {sample_file}")
    with open(sample_file, "r") as f:
        all_edges = json.load(f)

    # Initialize Claude classifier
    logger.info("\n🤖 Initializing Claude classifier...")
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))
    classifier = ClaudeClassifier(anthropic_client)

    # Collect results for each seed
    all_results = []

    for seed_name, meta in batch_metadata.items():
        batch_id = meta["batch_id"]
        logger.info(f"\n📥 Collecting results for {seed_name}: {batch_id}")

        # Filter edges for this seed
        seed_edges = [e for e in all_edges if e.get("seed_name") == seed_name]

        # Collect results
        results = classifier.collect_batch_results(
            batch_id=batch_id,
            edges=seed_edges,
            output_dir=str(output_dir),
        )

        all_results.extend(results)
        logger.success(f"✅ Collected {len(results)} results for {seed_name}")

    # Compare and compute metrics
    logger.info("\n📊 Computing comparison metrics...")
    comparator = ModelComparator()

    comparison_data = comparator.prepare_comparison_data(all_results)
    metrics = comparator.compute_all_metrics(
        qwen3_labels=comparison_data["qwen3_labels"],
        claude_labels=comparison_data["claude_labels"],
    )

    # Save metrics
    logger.info("\n💾 Saving metrics reports...")
    file_paths = comparator.save_metrics_report(
        metrics=metrics,
        output_dir=str(output_dir),
        prefix="qwen3_vs_claude",
    )

    # Print report
    comparator.print_metrics_report(metrics)

    logger.success("\n" + "=" * 80)
    logger.success("✅ COMPARISON COMPLETE!")
    logger.success("=" * 80)
    logger.success(f"Results saved to:")
    for key, path in file_paths.items():
        logger.success(f"  {key}: {path}")
    logger.success("=" * 80 + "\n")


def recalculate_metrics(args):
    """Recalculate metrics from existing results without re-fetching from API."""
    logger.info("=" * 80)
    logger.info("RECALCULATING METRICS FROM EXISTING RESULTS")
    logger.info("=" * 80)

    output_dir = Path(args.output_dir)

    # Find the most recent claude_results files
    logger.info(f"\n📂 Searching for Claude results files in: {output_dir}")

    result_files = sorted(output_dir.glob("claude_results_*.json"), reverse=True)

    if not result_files:
        logger.error(f"No Claude results files found in {output_dir}")
        logger.error("Please run with --collect first to generate results")
        return

    # Load all results from the files
    all_results = []

    for result_file in result_files:
        logger.info(f"📥 Loading results from: {result_file.name}")

        with open(result_file, "r") as f:
            data = json.load(f)

        # Extract results array from the file structure
        # File structure: {"batch_id": ..., "timestamp": ..., "total_edges": ..., "results": [...]}
        results = data.get("results", [])

        if results:
            all_results.extend(results)
            logger.success(f"   ✅ Loaded {len(results)} results")
        else:
            logger.warning(f"   ⚠️  No results found in file")

    if not all_results:
        logger.error("No results found in any files")
        return

    logger.info(f"\n📊 Total results loaded: {len(all_results)}")

    # Compare and compute metrics
    logger.info("\n📊 Computing comparison metrics...")
    comparator = ModelComparator()

    comparison_data = comparator.prepare_comparison_data(all_results)
    metrics = comparator.compute_all_metrics(
        qwen3_labels=comparison_data["qwen3_labels"],
        claude_labels=comparison_data["claude_labels"],
    )

    # Save metrics
    logger.info("\n💾 Saving metrics reports...")
    file_paths = comparator.save_metrics_report(
        metrics=metrics,
        output_dir=str(output_dir),
        prefix="qwen3_vs_claude",
    )

    # Print report
    comparator.print_metrics_report(metrics)

    logger.success("\n" + "=" * 80)
    logger.success("✅ METRICS RECALCULATION COMPLETE!")
    logger.success("=" * 80)
    logger.success(f"Results saved to:")
    for key, path in file_paths.items():
        logger.success(f"  {key}: {path}")
    logger.success("=" * 80 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Compare Qwen3 vs Claude classifications with stratified sampling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Sample and submit to Claude
  python scripts/compare_qwen3_vs_claude.py --sample --submit

  # Check batch status
  python scripts/compare_qwen3_vs_claude.py --status

  # Collect results and compute metrics
  python scripts/compare_qwen3_vs_claude.py --collect

  # Recalculate metrics from existing results (no API calls)
  python scripts/compare_qwen3_vs_claude.py --recalculate-metrics
        """,
    )

    # Actions
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Perform stratified sampling",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit batch to Claude API (requires --sample)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check batch status",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Collect results and compute metrics",
    )
    parser.add_argument(
        "--recalculate-metrics",
        action="store_true",
        help="Recalculate metrics from existing results (no API calls)",
    )

    # Parameters
    parser.add_argument(
        "--total-per-seed",
        type=int,
        default=200,
        help="Total samples per seed (default: 200)",
    )
    parser.add_argument(
        "--confidence",
        type=str,
        default="high",
        choices=["high", "low", "all"],
        help="Filter by confidence level: 'high', 'low', or 'all' (default: high)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-6",
        help="Claude model name (default: claude-sonnet-4-20250514)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/comparison_results",
        help="Output directory (default: ./data/comparison_results)",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.submit and not args.sample:
        parser.error("--submit requires --sample")

    # Execute actions
    if args.sample:
        sample_and_submit(args)
    elif args.status:
        check_status(args)
    elif args.collect:
        collect_and_compare(args)
    elif args.recalculate_metrics:
        recalculate_metrics(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

# python scripts/compare_qwen3_vs_claude.py --sample --submit --confidence high