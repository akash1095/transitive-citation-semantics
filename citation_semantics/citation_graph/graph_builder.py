"""
Citation Graph Builder

Builds multi-layer citation graphs from a seed paper.
"""

import time
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from tqdm import tqdm


class CitationGraphBuilder:
    """Builds 5-layer citation graphs (L-2 to L+2)."""

    def __init__(
        self,
        seed_paper_id: str = None,
        semantic_scholar_client=None,
        neo4j_client=None,
        cache_manager=None,
        config=None,
    ):
        """
        Initialize citation graph builder.

        Args:
            seed_paper_id: ID of the seed paper (L0)
            semantic_scholar_client: Semantic Scholar API client
            neo4j_client: Neo4j client for storing graph
            cache_manager: Cache manager for API responses
            config: Configuration object
        """
        self.seed_paper_id = seed_paper_id
        self.ss_client = semantic_scholar_client
        self.neo4j_client = neo4j_client
        self.cache_manager = cache_manager
        self.config = config

        # Statistics tracking
        self.stats = {
            "total_papers": 0,
            "total_relationships": 0,
            "papers_by_layer": {i: 0 for i in range(-2, 3)},
            "failed_papers": [],
        }

        logger.info(f"Citation graph builder initialized for seed: {seed_paper_id}")

    def build_layers(
        self,
        seed_paper_id: Optional[str] = None,
        backward: int = 2,
        forward: int = 2,
        max_papers_per_layer: Optional[int] = 100,
        rate_limit_delay: float = 1.0,
        year_filter: Optional[Dict[str, str]] = None,
        layer_config: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Build multi-layer citation graph (UNIFIED METHOD).

        This single method replaces:
        - add_paper_with_citations (simple)
        - add_paper_with_citation_network (extended)
        - add_paper_with_citation_network_from_api (complex)

        Args:
            seed_paper_id: ID of seed paper (overrides init)
            backward: Number of backward layers (references: L-1, L-2)
            forward: Number of forward layers (citations: L+1, L+2)
            max_papers_per_layer: Maximum papers per layer (None = unlimited, collect all)
            rate_limit_delay: Delay between API calls
            year_filter: Year filters {"citations": "2020:2023", "references": "2015:2020"}
            layer_config: Per-layer configuration with citation_filter, year_range, max_papers

        Returns:
            Statistics dictionary
        """
        if seed_paper_id:
            self.seed_paper_id = seed_paper_id

        if not self.seed_paper_id:
            raise ValueError("seed_paper_id must be provided")

        logger.info(f"Building citation graph: L-{backward} to L+{forward}")
        logger.info(f"Seed paper: {self.seed_paper_id}")

        try:
            # Step 1: Add seed paper (L0)
            tqdm.write(f"📄 Adding seed paper (L0)...")
            logger.info(f"Fetching seed paper: {self.seed_paper_id}")

            try:
                seed_paper = self.ss_client.get_paper(self.seed_paper_id)
            except Exception as e:
                logger.error(f"Failed to fetch seed paper {self.seed_paper_id}: {e}")
                raise ValueError(
                    f"Could not fetch seed paper {self.seed_paper_id}: {e}"
                )

            if not seed_paper:
                raise ValueError(f"Seed paper not found: {self.seed_paper_id}")

            logger.info(
                f"Seed paper fetched: {seed_paper.get('title', 'Unknown title')}"
            )
            logger.info(f"Adding seed paper to Neo4j with layer=0...")

            seed_id = self.neo4j_client.add_paper_from_json(
                seed_paper, layer=0, return_paper_id=True
            )

            logger.info(f"Seed paper added successfully with ID: {seed_id}")
            self.stats["total_papers"] += 1
            self.stats["papers_by_layer"][0] += 1

            # Track papers to process for each layer
            layer_papers = {0: [seed_id]}
            logger.info(f"L0 initialized with 1 paper")

            # Step 2: Build backward layers (L-1, L-2, ...)
            if backward > 0:
                tqdm.write(f"\n⬅️  Building backward layers (references)...")
                for layer_num in range(-1, -backward - 1, -1):
                    parent_layer = layer_num + 1

                    # Get layer-specific config
                    layer_key = f"L_minus_{abs(layer_num)}"
                    config = layer_config.get(layer_key, {}) if layer_config else {}

                    layer_papers[layer_num] = self._build_reference_layer(
                        parent_papers=layer_papers[parent_layer],
                        layer_number=layer_num,
                        max_papers=config.get("max_papers", max_papers_per_layer),
                        rate_limit_delay=rate_limit_delay,
                        year_filter=config.get("year_range")
                        or (year_filter.get("references") if year_filter else None),
                        citation_filter=config.get("citation_filter"),
                        citation_thresholds=config.get("citation_thresholds"),
                        sort_by=config.get("sort_by"),
                        limit_per_paper=config.get("limit_per_paper"),
                        expand_years=config.get("expand_years", False),
                    )

            # Step 3: Build forward layers (L+1, L+2, ...)
            if forward > 0:
                tqdm.write(f"\n➡️  Building forward layers (citations)...")
                for layer_num in range(1, forward + 1):
                    parent_layer = layer_num - 1

                    # Get layer-specific config
                    layer_key = f"L_plus_{layer_num}"
                    config = layer_config.get(layer_key, {}) if layer_config else {}

                    layer_papers[layer_num] = self._build_citation_layer(
                        parent_papers=layer_papers[parent_layer],
                        layer_number=layer_num,
                        max_papers=config.get("max_papers", max_papers_per_layer),
                        rate_limit_delay=rate_limit_delay,
                        year_filter=config.get("year_range")
                        or (year_filter.get("citations") if year_filter else None),
                        citation_filter=config.get("citation_filter"),
                        citation_thresholds=config.get("citation_thresholds"),
                        sort_by=config.get("sort_by"),
                        limit_per_paper=config.get("limit_per_paper"),
                        expand_years=config.get("expand_years", False),
                    )

            # Print summary
            tqdm.write(f"\n✅ Graph building complete!")
            tqdm.write(f"Total papers: {self.stats['total_papers']}")
            tqdm.write(f"Total relationships: {self.stats['total_relationships']}")
            tqdm.write(f"Papers by layer: {self.stats['papers_by_layer']}")

            return self.stats

        finally:
            if self.neo4j_client:
                self.neo4j_client.close()

    def _build_reference_layer(
        self,
        parent_papers: List[str],
        layer_number: int,
        max_papers: Optional[int],
        rate_limit_delay: float,
        year_filter: Optional[str] = None,
        citation_filter: Optional[int] = None,
        citation_thresholds: Optional[Dict[int, int]] = None,
        sort_by: Optional[str] = None,
        limit_per_paper: Optional[int] = None,
        expand_years: bool = False,
    ) -> List[str]:
        """
        Build a backward citation layer (references).

        Args:
            parent_papers: Paper IDs from parent layer
            layer_number: Layer number (negative, e.g., -1, -2)
            limit_per_parent: Maximum papers to add to this layer (None = unlimited)
            rate_limit_delay: API rate limit delay
            year_filter: Year filter (e.g., "2015:2020")
            citation_filter: Minimum citation count (e.g., 5)
            citation_thresholds: Stratified citation thresholds by year (e.g., {2015: 50, 2016: 30})
            sort_by: Field to sort papers by (e.g., "citationCount")
            limit_per_paper: Maximum references to collect per parent paper (None = unlimited)
            expand_years: If True, expand year ranges to individual years (default: False)

        Returns:
            List of paper IDs added in this layer
        """
        logger.info(
            f"Building reference layer L{layer_number} from {len(parent_papers)} parent papers"
        )

        if max_papers is None:
            logger.info("Unlimited mode - collecting ALL references")
        else:
            logger.info(f"Limited mode - max {max_papers} papers")

        if limit_per_paper:
            logger.info(f"Per-paper limit: {limit_per_paper} references per parent")

        if citation_thresholds:
            logger.info(f"Stratified citation thresholds by year:")
            for year, threshold in sorted(citation_thresholds.items()):
                logger.info(f"  {year}: >= {threshold} citations")
        elif citation_filter:
            logger.info(f"Citation filter: >= {citation_filter} citations")

        if sort_by:
            logger.info(f"Sorting papers by: {sort_by}")

        added_papers = []
        all_candidate_papers = []
        seen_paper_ids = set()  # Deduplication: track unique papers across all parents

        # Generate (paper_id, year_param) combinations
        paper_year_combinations = self._generate_paper_year_combinations(
            parent_papers, year_filter, expand_years
        )

        # Collect all candidate papers from all parents
        for parent_id, year_param in tqdm(
            paper_year_combinations, desc=f"Layer L{layer_number}", colour="blue"
        ):
            # Early stop: Layer-level limit reached
            if max_papers and len(all_candidate_papers) >= max_papers:
                logger.info(
                    f"Early stop: collected {len(all_candidate_papers)} candidates (>= max_papers={max_papers})"
                )
                break

            # Fetch references with pagination
            references = self.ss_client.get_paper_references(
                paper_id=parent_id,
                paginate=True,
                publication_year=year_param,
            )

            # Safety check - ensure references is not None
            if references is None:
                logger.warning(f"Failed to fetch references for {parent_id}, skipping")
                continue

            papers_from_this_parent = 0

            for ref_item in references:
                ref_paper = ref_item.get("citedPaper", {})
                ref_id = ref_paper.get("paperId")

                if not ref_id:
                    continue

                # Deduplication: Skip if already seen (O(1) lookup)
                if ref_id in seen_paper_ids:
                    continue

                # Apply citation filtering
                citation_count = ref_paper.get("citationCount", 0)

                # Determine threshold: stratified by year or simple filter
                if citation_thresholds:
                    paper_year = ref_paper.get("year")
                    threshold = citation_thresholds.get(
                        paper_year,
                        min(citation_thresholds.values()) if citation_thresholds else 0,
                    )
                else:
                    threshold = citation_filter or 0

                # Skip if below threshold
                if citation_count < threshold:
                    continue

                # Skip papers with 0 references (prevents API errors in next layer)
                reference_count = ref_paper.get("referenceCount", 0)
                if reference_count < 1:
                    continue

                # Mark as seen (O(1) add)
                seen_paper_ids.add(ref_id)

                # Collect paper
                all_candidate_papers.append(
                    {
                        "paper": ref_paper,
                        "ref_item": ref_item,
                        "parent_id": parent_id,
                        "ref_id": ref_id,
                    }
                )
                papers_from_this_parent += 1

                # Per-paper limit: Stop collecting from this parent
                if limit_per_paper and papers_from_this_parent >= limit_per_paper:
                    logger.debug(
                        f"Reached limit_per_paper={limit_per_paper} for parent {parent_id}"
                    )
                    break

            time.sleep(rate_limit_delay)

        # Sort papers if requested (default: no sorting, preserve API order)
        if sort_by:
            logger.info(
                f"Sorting {len(all_candidate_papers)} candidate papers by {sort_by}..."
            )
            all_candidate_papers.sort(
                key=lambda x: x["paper"].get(sort_by, 0),
                reverse=True,  # Descending order (highest first)
            )

        # Store papers to Neo4j (respecting max_papers limit)
        logger.info(f"Adding papers to Neo4j (max: {max_papers or 'unlimited'})...")
        for candidate in all_candidate_papers:
            # Check limit
            if max_papers and len(added_papers) >= max_papers:
                break

            # Store to Neo4j
            self._store_reference_to_graph(
                candidate["paper"],
                candidate["ref_item"],
                candidate["parent_id"],
                candidate["ref_id"],
                layer_number,
            )
            added_papers.append(candidate["ref_id"])

        logger.info(f"Added {len(added_papers)} papers to layer L{layer_number}")
        if max_papers:
            logger.info(
                f"Filtered out {len(all_candidate_papers) - len(added_papers)} papers"
            )
        return added_papers

    def _generate_paper_year_combinations(
        self,
        parent_papers: List[str],
        year_filter: Optional[str] = None,
        expand_years: bool = False,
    ) -> List[Tuple[str, Optional[str]]]:
        """
        Generate combinations of (paper_id, year_param) for fetching citations/references.

        By default (expand_years=False), uses year_filter directly in API calls.
        When expand_years=True, expands year ranges to individual years to avoid API 10k offset limit.

        Args:
            parent_papers: List of paper IDs
            year_filter: Year filter string (e.g., "2021:2025", "2024", or None)
            expand_years: If True, expand year ranges to individual years (default: False)

        Returns:
            List of tuples: [(paper_id, year_param), ...]

            When expand_years=False:
                [("abc123", "2021:2025"), ("def456", "2021:2025"), ...]

            When expand_years=True:
                [("abc123", "2021"), ("abc123", "2022"), ..., ("def456", "2021"), ...]
        """
        combinations = []

        if expand_years and year_filter and ":" in year_filter:
            # Parse year range and expand to individual years
            try:
                start_year, end_year = year_filter.split(":")
                start_year = int(start_year) if start_year else 2000
                end_year = int(end_year) if end_year else 2030

                # Create combination for each paper and each year
                for paper_id in parent_papers:
                    for year in range(start_year, end_year + 1):
                        combinations.append((paper_id, str(year)))

                logger.info(
                    f"Expanded {len(parent_papers)} papers × {end_year - start_year + 1} years = {len(combinations)} combinations"
                )
            except (ValueError, AttributeError) as e:
                logger.warning(f"Could not parse year range '{year_filter}': {e}")
                # Fallback: use original filter
                combinations = [(paper_id, year_filter) for paper_id in parent_papers]
        else:
            # Use year_filter directly in API call (no expansion)
            combinations = [(paper_id, year_filter) for paper_id in parent_papers]
            if year_filter:
                logger.info(
                    f"Using year filter '{year_filter}' for {len(parent_papers)} papers (no expansion)"
                )

        return combinations

    def _store_citation_to_graph(
        self,
        citing_paper: Dict[str, Any],
        cite_item: Dict[str, Any],
        parent_id: str,
        citing_id: str,
        layer_number: int,
    ) -> None:
        """
        Store a citation paper and its relationship to Neo4j.

        Args:
            citing_paper: Paper metadata dict
            cite_item: Citation item with contexts and intents
            parent_id: Parent paper ID (older/cited paper)
            citing_id: Citing paper ID (newer paper)
            layer_number: Layer number for the citing paper (newer)
        """
        # Add paper to Neo4j
        self.neo4j_client.add_paper_from_json(citing_paper, layer=layer_number)

        # Process contexts and intents
        contexts, intents = self.neo4j_client.process_contexts_with_intent(
            cite_item.get("contextsWithIntent")
        )

        # Add citation relationship (older->newer timeline flow)
        # citing_id is newer (L+1), parent_id is older (L0)
        self.neo4j_client.add_citation_relationship(
            newer_paper_id=citing_id,
            older_paper_id=parent_id,
            layer_from=layer_number,        # newer paper's layer
            layer_to=layer_number - 1,      # older paper's layer
            contexts=contexts,
            intents=intents,
            is_influential=cite_item.get("isInfluential"),
        )

        # Update stats
        self.stats["total_papers"] += 1
        self.stats["total_relationships"] += 1
        self.stats["papers_by_layer"][layer_number] += 1

    def _store_reference_to_graph(
        self,
        ref_paper: Dict[str, Any],
        ref_item: Dict[str, Any],
        parent_id: str,
        ref_id: str,
        layer_number: int,
    ) -> None:
        """
        Store a reference paper and its relationship to Neo4j.

        Args:
            ref_paper: Paper metadata dict
            ref_item: Reference item with contexts and intents
            parent_id: Parent paper ID (newer/citing paper)
            ref_id: Referenced paper ID (older paper)
            layer_number: Layer number for the referenced paper (older)
        """
        # Add paper to Neo4j
        self.neo4j_client.add_paper_from_json(ref_paper, layer=layer_number)

        # Process contexts and intents
        contexts, intents = self.neo4j_client.process_contexts_with_intent(
            ref_item.get("contextsWithIntent")
        )

        # Add citation relationship (older->newer timeline flow)
        # parent_id is newer (L0), ref_id is older (L-1)
        self.neo4j_client.add_citation_relationship(
            newer_paper_id=parent_id,
            older_paper_id=ref_id,
            layer_from=layer_number + 1,    # newer paper's layer
            layer_to=layer_number,          # older paper's layer
            contexts=contexts,
            intents=intents,
            is_influential=ref_item.get("isInfluential"),
        )

        # Update stats
        self.stats["total_papers"] += 1
        self.stats["total_relationships"] += 1
        self.stats["papers_by_layer"][layer_number] += 1

    def _build_citation_layer(
        self,
        parent_papers: List[str],
        layer_number: int,
        max_papers: Optional[int],
        rate_limit_delay: float,
        year_filter: Optional[str] = None,
        citation_filter: Optional[int] = None,
        citation_thresholds: Optional[Dict[int, int]] = None,
        sort_by: Optional[str] = None,
        limit_per_paper: Optional[int] = None,
        expand_years: bool = False,
    ) -> List[str]:
        """
        Build a forward citation layer (citations).

        Args:
            parent_papers: Paper IDs from parent layer
            layer_number: Layer number (positive, e.g., 1, 2)
            max_papers: Maximum papers to add to this layer (None = unlimited)
            rate_limit_delay: API rate limit delay
            year_filter: Year filter (e.g., "2020:2023")
            citation_filter: Minimum citation count (e.g., 5)
            citation_thresholds: Stratified citation thresholds by year (e.g., {2021: 50, 2022: 30})
            sort_by: Field to sort papers by (e.g., "citationCount")
            limit_per_paper: Maximum citations to collect per parent paper (None = unlimited)
            expand_years: If True, expand year ranges to individual years (default: False)

        Returns:
            List of paper IDs added in this layer
        """
        logger.info(
            f"Building citation layer L+{layer_number} from {len(parent_papers)} parent papers"
        )

        if max_papers is None:
            logger.info("Unlimited mode - collecting ALL citations")
        else:
            logger.info(f"Limited mode - max {max_papers} papers")

        if limit_per_paper:
            logger.info(f"Per-paper limit: {limit_per_paper} citations per parent")

        if citation_thresholds:
            logger.info(f"Stratified citation thresholds by year:")
            for year, threshold in sorted(citation_thresholds.items()):
                logger.info(f"  {year}: >= {threshold} citations")
        elif citation_filter:
            logger.info(f"Citation filter: >= {citation_filter} citations")

        if sort_by:
            logger.info(f"Sorting papers by: {sort_by}")

        added_papers = []
        all_candidate_papers = []
        seen_paper_ids = set()  # Deduplication: track unique papers across all parents

        # Generate (paper_id, year_param) combinations
        paper_year_combinations = self._generate_paper_year_combinations(
            parent_papers, year_filter, expand_years
        )

        # Collect all candidate papers from all parents
        for parent_id, year_param in tqdm(
            paper_year_combinations, desc=f"Layer L+{layer_number}", colour="green"
        ):
            # Early stop: Layer-level limit reached
            if max_papers and len(all_candidate_papers) >= max_papers:
                logger.info(
                    f"Early stop: collected {len(all_candidate_papers)} candidates (>= max_papers={max_papers})"
                )
                break

            # Fetch citations with pagination
            citations = self.ss_client.get_paper_citations(
                paper_id=parent_id,
                paginate=True,
                publication_year=year_param,
            )

            # Safety check - ensure citations is not None
            if citations is None:
                logger.warning(f"Failed to fetch citations for {parent_id}, skipping")
                continue

            papers_from_this_parent = 0

            for cite_item in citations:
                citing_paper = cite_item.get("citingPaper", {})
                citing_id = citing_paper.get("paperId")

                if not citing_id:
                    continue

                # Deduplication: Skip if already seen (O(1) lookup)
                if citing_id in seen_paper_ids:
                    continue

                # Apply citation filtering
                citation_count = citing_paper.get("citationCount", 0)

                # Determine threshold: stratified by year or simple filter
                if citation_thresholds:
                    paper_year = citing_paper.get("year")
                    threshold = citation_thresholds.get(
                        paper_year,
                        min(citation_thresholds.values()) if citation_thresholds else 0,
                    )
                else:
                    threshold = citation_filter or 0

                # Skip if below threshold
                if citation_count < threshold:
                    continue

                # Skip papers with 0 citations (prevents API errors in next layer)
                if citation_count < 1:
                    continue

                # Mark as seen (O(1) add)
                seen_paper_ids.add(citing_id)

                # Collect paper
                all_candidate_papers.append(
                    {
                        "paper": citing_paper,
                        "cite_item": cite_item,
                        "parent_id": parent_id,
                        "citing_id": citing_id,
                    }
                )
                papers_from_this_parent += 1

                # Per-paper limit: Stop collecting from this parent
                if limit_per_paper and papers_from_this_parent >= limit_per_paper:
                    logger.debug(
                        f"Reached limit_per_paper={limit_per_paper} for parent {parent_id}"
                    )
                    break

            time.sleep(rate_limit_delay)

        # Sort papers if requested (default: no sorting, preserve API order)
        if sort_by:
            logger.info(f"Sorting papers by: {sort_by}")
            logger.info(
                f"Sorting {len(all_candidate_papers)} candidate papers by {sort_by}..."
            )
            all_candidate_papers.sort(
                key=lambda x: x["paper"].get(sort_by, 0),
                reverse=True,  # Descending order (highest first)
            )

        # Store papers to Neo4j (respecting max_papers limit)
        logger.info(f"Adding papers to Neo4j (max: {max_papers or 'unlimited'})...")
        for candidate in all_candidate_papers:
            # Check limit
            if max_papers and len(added_papers) >= max_papers:
                break

            # Store to Neo4j
            self._store_citation_to_graph(
                candidate["paper"],
                candidate["cite_item"],
                candidate["parent_id"],
                candidate["citing_id"],
                layer_number,
            )
            added_papers.append(candidate["citing_id"])

        logger.info(f"Added {len(added_papers)} papers to layer L+{layer_number}")
        if max_papers:
            logger.info(
                f"Filtered out {len(all_candidate_papers) - len(added_papers)} papers"
            )
        return added_papers

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the built graph."""
        return self.stats

    @property
    def num_papers(self) -> int:
        """Get total number of papers in graph."""
        return self.stats["total_papers"]

    @property
    def num_relationships(self) -> int:
        """Get total number of relationships in graph."""
        return self.stats["total_relationships"]
