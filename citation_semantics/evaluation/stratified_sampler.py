"""
Stratified Sampling for Model Comparison

Samples edges from Neo4j databases using direction-based stratification:
- Backward relationships (layers -2, -1, 0): BUILDS_UPON, ORIGINATES, INVESTIGATES
- Forward relationships (layers 0, 1, 2): ADVANCES, TRANSFERS, BENCHMARKS, INVESTIGATES
"""

from typing import List, Dict, Any, Optional
import random
from loguru import logger

from citation_semantics.knowledge_graph import Neo4jClient


# Sampling configuration: 100 backward + 100 forward = 200 per seed
BACKWARD_CONFIG = {
    "layers": [-1, -2, 0],
    "BUILDS_UPON": 45,
    "ORIGINATES": 10,
    "INVESTIGATES": 45,
}

FORWARD_CONFIG = {
    "layers": [0, 1, 2],
    "ADVANCES": 25,
    "TRANSFERS": 25,
    "BENCHMARKS": 25,
    "INVESTIGATES": 25,
}


class StratifiedSampler:
    """Stratified sampling from multiple Neo4j databases."""

    def __init__(self, neo4j_configs: List[Dict[str, Any]]):
        """
        Initialize stratified sampler.

        Args:
            neo4j_configs: List of Neo4j connection configs, each with:
                - uri: Neo4j URI (e.g., "bolt://localhost:7687")
                - user: Username
                - password: Password
                - database: Database name
                - seed_name: Name of seed (e.g., "deberta", "vit")
        """
        self.configs = neo4j_configs
        self.clients = {}

        # Initialize clients
        for config in neo4j_configs:
            seed_name = config["seed_name"]
            client = Neo4jClient(
                uri=config["uri"],
                user=config["user"],
                password=config["password"],
                database=config.get("database", "neo4j"),
            )
            client.connect()
            self.clients[seed_name] = client
            logger.info(f"Connected to {seed_name} database at {config['uri']}")

    def close_all(self):
        """Close all Neo4j connections."""
        for seed_name, client in self.clients.items():
            client.close()
            logger.info(f"Closed connection to {seed_name} database")

    def _query_edges(
        self,
        seed_name: str,
        relationship_type: str,
        layers: List[int],
        limit: Optional[int] = None,
        confidence_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query edges for a relationship type across specified layers."""
        client = self.clients.get(seed_name)
        if not client:
            return []

        query = """
        MATCH (citing:Paper)-[r]->(cited:Paper)
        WHERE citing.abstract IS NOT NULL
          AND cited.abstract IS NOT NULL
          AND type(r) = $relationship_type
          AND citing.layer IN $layers
        """

        if confidence_filter:
            query += " AND r.confidence = $confidence_filter"

        query += """
        OPTIONAL MATCH (citing)-[cites:CITES]->(cited)
        WITH citing, cited, r, cites
        ORDER BY citing.citation_count DESC, cited.citation_count DESC
        """

        if limit:
            query += f"\nLIMIT {limit}"

        query += """
        RETURN
            citing.paper_id AS citing_paper_id,
            citing.title AS citing_title,
            citing.abstract AS citing_abstract,
            citing.year AS citing_year,
            citing.layer AS citing_layer,
            citing.citation_count AS citing_citation_count,
            cited.paper_id AS cited_paper_id,
            cited.title AS cited_title,
            cited.abstract AS cited_abstract,
            cited.year AS cited_year,
            cited.layer AS cited_layer,
            cited.citation_count AS cited_citation_count,
            type(r) AS relationship_type,
            r.confidence AS confidence,
            r.evidence AS evidence,
            r.explanation AS explanation,
            cites.contexts AS citation_contexts,
            cites.intents AS citation_intents
        """

        params = {"relationship_type": relationship_type, "layers": layers}
        if confidence_filter:
            params["confidence_filter"] = confidence_filter

        results = client.execute_query(query, params)
        edges = []
        for r in results:
            edge = dict(r)
            edge["seed_name"] = seed_name
            edges.append(edge)
        return edges

    def _sample_direction(
        self,
        seed_name: str,
        config: Dict[str, Any],
        confidence_filter: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Sample edges for one direction (backward or forward)."""
        layers = config["layers"]
        all_edges = []

        for rel_type, target_count in config.items():
            if rel_type == "layers":
                continue

            edges = self._query_edges(
                seed_name=seed_name,
                relationship_type=rel_type,
                layers=layers,
                limit=target_count,
                confidence_filter=confidence_filter,
            )
            all_edges.extend(edges)
            logger.info(f"  {seed_name} | {rel_type}: {len(edges)}/{target_count}")

        return all_edges

    def stratified_sample(
        self,
        total_per_seed: int = 200,
        confidence_filter: Optional[str] = "high",
    ) -> List[Dict[str, Any]]:
        """
        Perform stratified sampling using backward/forward configuration.

        Samples 100 backward edges + 100 forward edges = 200 per seed.

        Args:
            total_per_seed: Total samples per seed (default: 200, must be 200 for config)
            confidence_filter: Filter by confidence level - "high", "low", or None

        Returns:
            List of sampled edges with metadata
        """
        if total_per_seed != 200:
            logger.warning(f"Config expects 200 samples (100 backward + 100 forward). Using 200.")
            total_per_seed = 200

        logger.info(f"Stratified sampling:")
        logger.info(f"  Seeds: {list(self.clients.keys())}")
        logger.info(f"  Backward: layers {BACKWARD_CONFIG['layers']}")
        logger.info(f"  Forward: layers {FORWARD_CONFIG['layers']}")
        logger.info(f"  Confidence: {confidence_filter or 'all'}")

        all_samples = []

        for seed_name in self.clients.keys():
            logger.info(f"\n{seed_name}:")

            backward = self._sample_direction(seed_name, BACKWARD_CONFIG, confidence_filter)
            forward = self._sample_direction(seed_name, FORWARD_CONFIG, confidence_filter)

            seed_samples = backward + forward

            if len(seed_samples) < total_per_seed:
                logger.warning(
                    f"  Collected {len(seed_samples)}/200 "
                    f"(backward: {len(backward)}/100, forward: {len(forward)}/100)"
                )
            elif len(seed_samples) > total_per_seed:
                seed_samples = random.sample(seed_samples, total_per_seed)

            all_samples.extend(seed_samples)

        # Add edge IDs
        for i, edge in enumerate(all_samples):
            edge["edge_id"] = i

        logger.success(f"Total samples: {len(all_samples)}")
        return all_samples

