#!/usr/bin/env python3
"""
Build Full Citation Graph with Config

Builds a 5-layer citation graph (L-2 to L+2) from a seed paper.
Uses configuration file for citation filtering and year ranges.
"""

import os
import sys
from pathlib import Path

import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from citation_semantics.config import Config
from citation_semantics.data_sources.semantic_scholar import SemanticScholarClient
from citation_semantics.knowledge_graph.neo4j_client import Neo4jClient
from citation_semantics.citation_graph.graph_builder import CitationGraphBuilder
from loguru import logger

# Initialize config and setup logging
app_config = Config()
app_config.setup_logging()
from dotenv import load_dotenv

load_dotenv()


def load_config(config_name: str = "deberta"):
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / "configs" / "graph_config.yaml"

    with open(config_path, "r") as f:
        all_configs = yaml.safe_load(f)

    if config_name not in all_configs:
        raise ValueError(f"Config '{config_name}' not found in graph_config.yaml")

    return all_configs[config_name]


def main():
    """Build a full citation graph with config-based filtering."""

    # Load configuration (default: deberta)
    config_name = os.getenv("GRAPH_CONFIG", "deberta")
    config = load_config(config_name)

    # Extract config values
    seed_paper_id = config["seed_paper_id"]
    seed_year = config["seed_year"]

    # Get credentials from environment
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "your_password")
    ss_api_key = os.getenv("SS_API_KEY", None)

    logger.info("=" * 70)
    logger.info(f"Building Citation Graph with Config: {config_name}")
    logger.info("=" * 70)
    logger.info(f"Seed paper: {seed_paper_id}")
    logger.info(f"Seed year: {seed_year}")
    logger.info("")
    logger.info("Layer Configuration:")

    # Get filters from config
    filters = config.get("filters", {})

    for layer in ["L_minus_2", "L_minus_1", "L_plus_1", "L_plus_2"]:
        if layer in filters:
            layer_cfg = filters[layer]
            logger.info(f"  {layer}:")
            logger.info(f"    Year range: {layer_cfg.get('year_range', 'Any')}")

            # Handle both citation_filter (single) and citation_thresholds (stratified)
            if "citation_thresholds" in layer_cfg:
                logger.info(f"    Citation thresholds (stratified by year):")
                for year, threshold in sorted(layer_cfg["citation_thresholds"].items()):
                    logger.info(f"      {year}: >= {threshold}")
            elif "citation_filter" in layer_cfg:
                logger.info(
                    f"    Citation filter: >= {layer_cfg.get('citation_filter', 0)}"
                )

            if layer_cfg.get("max_papers"):
                logger.info(f"    Max papers: {layer_cfg['max_papers']}")

            if layer_cfg.get("sort_by"):
                logger.info(f"    Sort by: {layer_cfg['sort_by']}")

    logger.info("=" * 70)
    logger.warning("⚠️  This may take a LONG time and collect many papers!")
    logger.info("=" * 70)

    try:
        # Initialize Semantic Scholar client
        logger.info("\n📡 Initializing Semantic Scholar client...")
        if not ss_api_key:
            logger.warning("⚠️  No API key found - using public rate limits")
            logger.warning(
                "⚠️  This will be VERY SLOW (3 second delay between requests)"
            )
            logger.warning(
                "⚠️  Get an API key from: https://www.semanticscholar.org/product/api"
            )

        ss_client = SemanticScholarClient(
            api_key=ss_api_key, rate_limit_delay=3.0 if not ss_api_key else 0.5
        )

        # Initialize Neo4j client
        logger.info("🗄️  Initializing Neo4j client...")
        neo4j_client = Neo4jClient(
            uri=neo4j_uri, user=neo4j_user, password=neo4j_password
        )

        # Test Neo4j connection
        logger.info("🔌 Testing Neo4j connection...")
        neo4j_client.connect()
        logger.info("✅ Neo4j connection successful!")

        # Initialize graph builder
        logger.info("\n🏗️  Initializing Citation Graph Builder...")
        builder = CitationGraphBuilder(
            seed_paper_id=seed_paper_id,
            semantic_scholar_client=ss_client,
            neo4j_client=neo4j_client,
        )

        # Build the graph with config-based filtering
        logger.info("\n🚀 Building citation graph with config-based filtering...")
        logger.info("Layers: L-2, L-1, L0, L+1, L+2")

        stats = builder.build_layers(
            backward=0,
            forward=3,
            max_papers_per_layer=None,  # Default to unlimited (overridden by layer_config)
            rate_limit_delay=3.0 if not ss_api_key else 0.5,
            layer_config=config.get("filters", {}),  # ← Use filters from config
        )

        # Print results
        logger.info("\n" + "=" * 60)
        logger.info("✅ Graph Building Complete!")
        logger.info("=" * 60)
        logger.info(f"Total papers: {stats['total_papers']}")
        logger.info(f"Total relationships: {stats['total_relationships']}")
        logger.info("\nPapers by layer:")
        for layer in sorted(stats["papers_by_layer"].keys()):
            count = stats["papers_by_layer"][layer]
            logger.info(f"  L{layer:+d}: {count} papers")

        if stats["failed_papers"]:
            logger.warning(f"\nFailed papers: {len(stats['failed_papers'])}")

        logger.info("\n🎉 Success! Full graph is now stored in Neo4j.")
        logger.info(f"📊 View at: http://localhost:7474")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
