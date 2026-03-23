#!/usr/bin/env python3
"""
Build Simple Citation Graph

Builds a 5-layer citation graph (L-2 to L+2) from a seed paper.
"""

import os
import sys
from pathlib import Path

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


def main():
    """Build a simple citation graph."""

    # Configuration
    SEED_PAPER_ID = "268d347e8a55b5eb82fb5e7d2f800e33c75ab18a"
    MAX_PAPERS_PER_LAYER = 10
    CITATION_YEAR = "2021:2025"
    REFERENCE_YEAR = "2019"

    # Get credentials from environment
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "your_password")
    ss_api_key = os.getenv("SS_API_KEY", None)

    logger.info("=" * 60)
    logger.info("Building Simple Citation Graph")
    logger.info("=" * 60)
    logger.info(f"Seed paper: {SEED_PAPER_ID}")
    logger.info(f"Max papers per layer: {MAX_PAPERS_PER_LAYER}")
    logger.info(f"Citation year filter: {CITATION_YEAR}")
    logger.info(f"Reference year filter: {REFERENCE_YEAR}")
    logger.info("=" * 60)

    try:
        # Initialize Semantic Scholar client
        logger.info("\n📡 Initializing Semantic Scholar client...")
        if not ss_api_key:
            logger.warning("⚠️  No API key found - using public rate limits")
            logger.warning("⚠️  This will be SLOW (3 second delay between requests)")
            logger.warning(
                "⚠️  Get an API key from: https://www.semanticscholar.org/product/api"
            )

        ss_client = SemanticScholarClient(
            api_key=ss_api_key, rate_limit_delay=3.0 if not ss_api_key else 1.0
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
            seed_paper_id=SEED_PAPER_ID,
            semantic_scholar_client=ss_client,
            neo4j_client=neo4j_client,
        )

        # Build the graph
        logger.info("\n🚀 Building citation graph...")
        logger.info("This will build layers: L-2, L-1, L0, L+1, L+2")

        stats = builder.build_layers(
            backward=2,
            forward=2,
            max_papers_per_layer=MAX_PAPERS_PER_LAYER,
            rate_limit_delay=3.0 if not ss_api_key else 1.0,
            year_filter={"citations": CITATION_YEAR, "references": REFERENCE_YEAR},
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

        logger.info("\n🎉 Success! Graph is now stored in Neo4j.")
        logger.info(f"📊 View at: http://localhost:7474")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
