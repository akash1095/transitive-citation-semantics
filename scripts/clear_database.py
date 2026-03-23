#!/usr/bin/env python3
"""
Clear Neo4j Database

Deletes all nodes and relationships from the Neo4j database.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from citation_semantics.config import Config
from citation_semantics.knowledge_graph.neo4j_client import Neo4jClient
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# Initialize config and setup logging
app_config = Config()
app_config.setup_logging()


def main():
    """Clear the Neo4j database."""

    # Get credentials from environment
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7688")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "your_password")

    logger.info("=" * 70)
    logger.info("Clearing Neo4j Database")
    logger.info("=" * 70)
    logger.warning("⚠️  This will DELETE ALL nodes and relationships!")
    logger.info("=" * 70)

    # Ask for confirmation
    response = input("\nAre you sure you want to continue? (yes/no): ")
    if response.lower() != "yes":
        logger.info("Operation cancelled.")
        return

    try:
        # Initialize Neo4j client
        logger.info("\n🗄️  Connecting to Neo4j...")
        neo4j_client = Neo4jClient(
            uri=neo4j_uri, user=neo4j_user, password=neo4j_password
        )

        # Test connection
        neo4j_client.connect()
        logger.info("✅ Connected to Neo4j")

        # Count existing nodes
        count_query = "MATCH (n) RETURN count(n) as count"
        result = neo4j_client.execute_query(count_query)
        node_count = result[0]["count"] if result else 0

        logger.info(f"\n📊 Current database stats:")
        logger.info(f"   Total nodes: {node_count}")

        if node_count == 0:
            logger.info("\n✅ Database is already empty!")
            return

        # Delete all nodes and relationships
        logger.info("\n🗑️  Deleting all nodes and relationships...")
        delete_query = "MATCH (n) DETACH DELETE n"
        neo4j_client.execute_query(delete_query)

        # Verify deletion
        result = neo4j_client.execute_query(count_query)
        remaining = result[0]["count"] if result else 0

        if remaining == 0:
            logger.info("✅ Database cleared successfully!")
        else:
            logger.warning(f"⚠️  {remaining} nodes remaining")

        # Close connection
        neo4j_client.close()
        logger.info("\n✅ Done!")

    except Exception as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
