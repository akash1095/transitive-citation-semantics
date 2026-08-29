#!/usr/bin/env python3
"""
Test Extraction Setup

Validates that all components are properly configured and ready for extraction.

Usage:
    python scripts/test_extraction_setup.py
"""

import sys
from pathlib import Path
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger


def test_imports():
    """Test that all required modules can be imported."""
    logger.info("Testing imports...")

    try:
        from citation_semantics.relationship import (
            OpenAIClient,
            OpenAIConfig,
            RelationshipExtractor,
            Relationship,
            RelationshipAnalysis,
            format_prompt,
        )
        from citation_semantics.knowledge_graph import Neo4jClient

        logger.info("✅ All imports successful")
        return True
    except ImportError as e:
        logger.error(f"❌ Import failed: {e}")
        return False


def test_config():
    """Test that configuration file exists and is valid."""
    logger.info("Testing configuration...")

    config_path = project_root / "configs" / "extraction.yaml"
    if not config_path.exists():
        logger.error(f"❌ Config file not found: {config_path}")
        return False

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Check required sections
        required_sections = ["openai", "extraction", "neo4j", "logging"]
        for section in required_sections:
            if section not in config:
                logger.error(f"❌ Missing config section: {section}")
                return False

        logger.info("✅ Configuration file valid")
        return True
    except Exception as e:
        logger.error(f"❌ Config validation failed: {e}")
        return False


def test_openai_connection():
    """Test connection to OpenAI-compatible API server (vLLM)."""
    logger.info("Testing OpenAI-compatible API connection...")

    try:
        import httpx

        # Load config
        config_path = project_root / "configs" / "extraction.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        base_url = config["openai"]["base_url"]
        api_key = config["openai"]["api_key"]
        configured_model = config["openai"]["model"]

        # Try to connect to /v1/models endpoint
        client = httpx.Client(timeout=10.0)
        headers = {}
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            response = client.get(f"{base_url}/models", headers=headers)

            if response.status_code == 200:
                models_data = response.json()
                models = models_data.get("data", [])
                logger.info(
                    f"✅ OpenAI-compatible API connected. Available models: {len(models)}"
                )

                # Check if configured model is available
                model_ids = [m.get("id", "") for m in models]

                if any(configured_model in mid for mid in model_ids):
                    logger.info(f"✅ Model '{configured_model}' is available")
                else:
                    logger.warning(
                        f"⚠️  Model '{configured_model}' not found in model list"
                    )
                    logger.warning(f"   Available models: {model_ids}")
                    logger.info(f"   This may be OK if vLLM is serving the model")

                return True
            else:
                logger.error(f"❌ API returned status {response.status_code}")
                return False
        except httpx.ConnectError:
            logger.error(f"❌ Cannot connect to {base_url}")
            logger.info("   Make sure vLLM server is running")
            logger.info(
                "   For local: python -m vllm.entrypoints.openai.api_server --model <model>"
            )
            logger.info("   For Vast.ai: Check your endpoint URL and API key")
            return False

    except Exception as e:
        logger.error(f"❌ OpenAI-compatible API connection failed: {e}")
        return False


def test_neo4j_connection():
    """Test connection to Neo4j database."""
    logger.info("Testing Neo4j connection...")

    try:
        from citation_semantics.knowledge_graph import Neo4jClient

        # Load config
        config_path = project_root / "configs" / "extraction.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        neo4j_config = config["neo4j"]

        # Try to connect
        client = Neo4jClient(
            uri=neo4j_config["uri"],
            username=neo4j_config["username"],
            password=neo4j_config["password"],
            database=neo4j_config.get("database", "neo4j"),
        )

        # Test query
        result = client.execute_query("RETURN 1 AS test")

        if result and result[0]["test"] == 1:
            logger.info("✅ Neo4j connected successfully")

            # Check for papers
            papers_query = "MATCH (p:Paper) RETURN count(p) AS count"
            papers_result = client.execute_query(papers_query)
            paper_count = papers_result[0]["count"] if papers_result else 0
            logger.info(f"   Found {paper_count:,} papers in database")

            # Check for citations
            citations_query = "MATCH ()-[c:CITES]->() RETURN count(c) AS count"
            citations_result = client.execute_query(citations_query)
            citation_count = citations_result[0]["count"] if citations_result else 0
            logger.info(f"   Found {citation_count:,} citations in database")

            client.close()
            return True
        else:
            logger.error("❌ Neo4j query failed")
            return False

    except Exception as e:
        logger.error(f"❌ Neo4j connection failed: {e}")
        logger.info("   Check Neo4j credentials in configs/extraction.yaml")
        return False


def main():
    """Run all tests."""
    logger.info("=" * 80)
    logger.info("EXTRACTION SETUP VALIDATION")
    logger.info("=" * 80)

    results = {
        "Imports": test_imports(),
        "Configuration": test_config(),
        "OpenAI API Connection": test_openai_connection(),
        "Neo4j Connection": test_neo4j_connection(),
    }

    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)

    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        logger.info(f"{test_name:20s}: {status}")

    all_passed = all(results.values())

    if all_passed:
        logger.info("\n🎉 All tests passed! Ready to extract relationships.")
        logger.info("\nNext steps:")
        logger.info(
            "  1. Test with small sample: python scripts/extract_relationships.py --limit 100"
        )
        logger.info("  2. Run full extraction: python scripts/extract_relationships.py")
    else:
        logger.warning("\n⚠️  Some tests failed. Fix issues before running extraction.")

    logger.info("=" * 80)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
