#!/usr/bin/env python3
"""
Relationship Extraction Script

Extract semantic relationships from citation network using LLM inference.
Supports resumable processing - can stop and restart without duplication.

Uses batch processing mode with OpenAI-compatible API for high throughput.

Usage:
    # Full extraction with default config
    python scripts/extract_relationships.py

    # With custom config
    python scripts/extract_relationships.py --config configs/extraction.yaml

    # Test run (limit to 100 pairs)
    python scripts/extract_relationships.py --limit 100

    # Override settings
    python scripts/extract_relationships.py --batch-size 50 --max-concurrent 16

    # Show statistics only
    python scripts/extract_relationships.py --stats-only
"""

import sys
import signal
from pathlib import Path
from typing import Optional
import argparse
import yaml

from loguru import logger

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from citation_semantics.relationship.openai_client import OpenAIClient, OpenAIConfig
from citation_semantics.relationship.extractor import RelationshipExtractor
from citation_semantics.knowledge_graph.neo4j_client import Neo4jClient


# Global flag for graceful shutdown
shutdown_requested = False


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global shutdown_requested
    logger.warning("\n⚠️  Shutdown requested. Finishing current batch...")
    shutdown_requested = True


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict):
    """Configure logging based on config."""
    logger.remove()  # Remove default handler

    # Console logging
    log_level = config.get("logging", {}).get("level", "INFO")
    log_format = config.get("logging", {}).get(
        "format",
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )
    logger.add(sys.stderr, level=log_level, format=log_format)

    # File logging
    file_config = config.get("logging", {}).get("file", {})
    if file_config.get("enabled", False):
        log_path = file_config.get("path", "logs/extraction.log")
        logger.add(
            log_path,
            level=log_level,
            format=log_format,
            rotation=file_config.get("rotation", "1 day"),
            retention=file_config.get("retention", "7 days"),
        )


def show_statistics(neo4j_client: Neo4jClient):
    """Display relationship extraction statistics."""
    stats = neo4j_client.get_relationship_statistics()

    logger.info(f"\n{'='*80}")
    logger.info("RELATIONSHIP EXTRACTION STATISTICS")
    logger.info(f"{'='*80}")
    logger.info(f"Total citation pairs: {stats['total_citation_pairs']:,}")
    logger.info(f"Total relationships extracted: {stats['total']:,}")
    logger.info(f"Coverage: {stats['coverage_pct']:.1f}%")
    logger.info(f"\nBy Relationship Type:")

    for rel_type, count in sorted(
        stats["by_type"].items(), key=lambda x: x[1], reverse=True
    ):
        pct = (count / stats["total"] * 100) if stats["total"] > 0 else 0
        logger.info(f"  {rel_type:20s}: {count:6,} ({pct:5.1f}%)")

    logger.info(f"{'='*80}\n")


def main():
    """Main extraction function."""
    parser = argparse.ArgumentParser(
        description="Extract semantic relationships from citation network"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/extraction.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of pairs to process (overrides config)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Max concurrent requests (overrides config)",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Show statistics and exit (no extraction)",
    )

    args = parser.parse_args()

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Setup logging
    setup_logging(config)

    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize Neo4j client
    logger.info("Initializing Neo4j client...")
    neo4j_config = config.get("neo4j", {})
    neo4j_client = Neo4jClient(
        uri=neo4j_config.get("uri", "bolt://localhost:7688"),
        user=neo4j_config.get("username", "neo4j"),
        password=neo4j_config.get("password", ""),
        database=neo4j_config.get("database", "neo4j"),
    )
    neo4j_client.connect()

    # Show statistics if requested
    if args.stats_only:
        show_statistics(neo4j_client)
        neo4j_client.close()
        return

    # Initialize OpenAI-compatible LLM client
    logger.info("Initializing OpenAI-compatible LLM client...")
    openai_config_dict = config["openai"]
    openai_config = OpenAIConfig(
        base_url=openai_config_dict["base_url"],
        api_key=openai_config_dict["api_key"],
        model=openai_config_dict["model"],
        temperature=openai_config_dict["temperature"],
        max_tokens=openai_config_dict["max_tokens"],
        timeout=openai_config_dict["timeout"],
        max_retries=openai_config_dict["max_retries"],
        use_guided_json=openai_config_dict.get("use_guided_json", False),
        enable_thinking=openai_config_dict.get("enable_thinking", True),
    )
    llm_client = OpenAIClient(config=openai_config)

    # Initialize extractor
    extraction_config = config["extraction"]
    batch_size = args.batch_size or extraction_config["batch_size"]
    max_concurrent = args.max_concurrent or extraction_config["max_concurrent"]

    logger.info(
        f"Initializing extractor: batch_size={batch_size}, "
        f"max_concurrent={max_concurrent}"
    )

    extractor = RelationshipExtractor(
        llm_client=llm_client,
        neo4j_client=neo4j_client,
        batch_size=batch_size,
        max_concurrent=max_concurrent,
    )

    # Get extraction filters
    filters = extraction_config.get("filters", {})
    min_citation_count = filters.get("min_citation_count", 0)
    head_min_year = filters.get("head_min_year")
    tail_min_year = filters.get("tail_min_year")
    limit = args.limit or extraction_config.get("limit")

    logger.info(
        f"\nExtraction filters:\n"
        f"  Min citation count: {min_citation_count}\n"
        f"  Head min year: {head_min_year or 'None'}\n"
        f"  Tail min year: {tail_min_year or 'None'}\n"
        f"  Limit: {limit or 'None (all)'}\n"
    )

    # Show current statistics
    logger.info("\nCurrent statistics:")
    show_statistics(neo4j_client)

    # Run extraction
    logger.info("Starting relationship extraction...\n")

    try:
        import asyncio

        stats = asyncio.run(
            extractor.extract_semantic_relationships(
                min_citation_count=min_citation_count,
                limit=limit,
            )
        )

        logger.info("\n✅ Extraction completed successfully!")

    except KeyboardInterrupt:
        logger.warning("\n⚠️  Extraction interrupted by user")
        logger.info(
            "Progress has been saved. You can resume by running this script again."
        )

    except Exception as e:
        logger.error(f"\n❌ Extraction failed: {e}")
        raise

    finally:
        # Show final statistics
        logger.info("\nFinal statistics:")
        show_statistics(neo4j_client)

        # Cleanup
        logger.info("Closing connections...")
        neo4j_client.close()
        logger.info("Done!")


if __name__ == "__main__":
    main()
